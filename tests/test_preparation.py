"""Tables and arrays in memory become checked daily data."""

import datetime as dt
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from xarray.conventions import encode_cf_variable

import climate_indicate as ci

DAYS = pd.date_range("2001-01-01", periods=5, name="date")
TIME = DAYS.to_numpy()
RAIN = [0.0, 12.5, 3.0, 0.0, 40.0]


def _create_table(index: Any = DAYS) -> pd.DataFrame:
    return pd.DataFrame({"HUE": RAIN, "007": RAIN[::-1]}, index=index)


def test_table_has_one_station_per_column() -> None:
    pr = ci.prepare(_create_table(), "pr", "mm d-1")
    assert pr.name == "pr"
    assert pr.dims == ("time", "station")
    assert pr.attrs == {"units": "mm d-1"}
    assert pr.station.values.tolist() == ["HUE", "007"]
    assert pr.sel(station="007").values.tolist() == RAIN[::-1]
    assert ci.calculate_rx_nday(pr, days=1).sizes == {"time": 1, "station": 2}


def test_series_array_and_table_give_the_same_values() -> None:
    column = _create_table()["HUE"]
    from_series = ci.prepare(column, "pr", "mm d-1")
    from_numpy = ci.prepare(np.array(RAIN), "pr", "mm d-1", time=DAYS)
    from_xarray = ci.prepare(
        xr.DataArray(RAIN, {"time": TIME}, "time", "rain", {"units": "mm"}), "pr"
    )
    assert from_series.dims == ("time",)
    xr.testing.assert_identical(from_series, from_numpy)
    xr.testing.assert_identical(from_series, from_xarray)


def test_masked_values_of_an_array_are_missing() -> None:
    values = np.ma.masked_equal([1, -99, 3], -99)
    pr = ci.prepare(values, "pr", "mm d-1", time=DAYS[:3])
    np.testing.assert_array_equal(pr.values, [1, np.nan, 3])


def test_first_axis_of_an_array_is_time() -> None:
    values = np.arange(30.0).reshape(5, 2, 3)
    tas = ci.prepare(values, "tas", "degC", time=DAYS)
    assert tas.dims[0] == "time"
    np.testing.assert_array_equal(tas.values, values)
    with pytest.raises(ValueError, match="'time': length 2 .* length 5"):
        ci.prepare(np.moveaxis(values, 0, 1), "tas", "degC", time=DAYS)


def test_days_are_sorted_and_absent_days_added() -> None:
    table = _create_table().iloc[[4, 0, 2, 1]]
    pr = ci.prepare(table, "pr", "mm d-1").sel(station="HUE")
    assert pr.time.values.astype("M8[D]").tolist() == [day.date() for day in DAYS]
    np.testing.assert_array_equal(pr.values, [0, 12.5, 3, np.nan, 40])


def test_time_axis_of_a_grid_comes_first() -> None:
    values = np.arange(10.0).reshape(2, 5)
    grid = xr.DataArray(
        values,
        {"latitude": ("x", [16.0, 17.0]), "valid_time": TIME + np.timedelta64(7, "h")},
        ("x", "valid_time"),
        attrs={"units": "K"},
    )
    # Forecast files keep the start of the run in a coordinate "time".
    tas = ci.prepare((grid + 273.15).assign_coords(time=0), "tas", "K")
    assert tas.dims == ("time", "x")
    assert "lat" in tas.coords
    assert tas.indexes["time"].equals(DAYS)
    np.testing.assert_allclose(tas.values, values.T, atol=1e-9)


@pytest.mark.parametrize("dtype", ["Float64", "Int64", "double[pyarrow]"])
def test_empty_cells_of_pandas_types_are_missing(dtype: Any) -> None:
    table = pd.DataFrame({"HUE": [1, None, 3], "HNI": [4, 5, None]}, DAYS[:3], dtype=dtype)
    pr = ci.prepare(table, "pr", "mm d-1")
    np.testing.assert_array_equal(pr.values, [[1, 4], [np.nan, 5], [3, np.nan]])
    # A column chosen from a table with two levels has a pair as its name.
    column = pd.concat({"rain": table}, axis=1)[("rain", "HUE")]
    pr = ci.prepare(column, "pr", "mm d-1")
    np.testing.assert_array_equal(pr.values, [1, np.nan, 3])


@pytest.mark.parametrize("dtype", ["float64", "float32", "Float64", "object"])
def test_missing_codes_become_nan_before_units_change(dtype: Any) -> None:
    table = pd.DataFrame({"HUE": [290.0, -99.9, 291.0, 9999.0, 292.0]}, index=DAYS)
    tas = ci.prepare(
        table.astype(dtype).astype(float) if dtype == "object" else table.astype(dtype),
        "tas",
        "K",
        missing=[-99.9, 9999],
    )
    expected = [[16.85], [np.nan], [17.85], [np.nan], [18.85]]
    np.testing.assert_allclose(tas.values, expected, atol=1e-4)


@pytest.mark.parametrize(
    ("dtype", "raw", "scale", "offset", "code"),
    [
        ("int16", [4899, 4900, 4901], np.float32(0.01), np.float32(-50), -1),
        # The same numbers from Zarr, whose attributes have no 32 bits.
        ("int16", [4899, 4900, 4901], float(np.float32(0.01)), -50.0, -1),
        ("int32", [-3_000_002, -3_000_001, -3_000_000], 1.0, 3e6, -1),
        ("int16", [3, -200, 0], 0.5, 0.0, -99.8),
        # Stored half a step away from the code, or a little more.
        ("int16", [-24841, -24840, -24800], np.float32(12.4 / 65534), np.float32(3.7), -1),
        # The number xarray stores for float32 data; the nearest one is -8 388 620.
        ("int32", [0, -8_388_621, 1], np.float32(8.893e-6), np.float32(-25.3), -99.9),
        # Decimals with a factor are not packed: the factor is no step between them.
        ("float32", [-1.2, -1.0, -0.8], 10.0, 0.0, -10),
        ("float32", [-102, -101, -100], np.float32(0.1), np.float32(10), -0.1),
    ],
)
def test_code_in_a_packed_file_is_the_number_stored_for_it(
    dtype: str, raw: list[float], scale: float, offset: float, code: float
) -> None:
    stored = np.array(raw, dtype), {"scale_factor": scale, "add_offset": offset}
    source = xr.Dataset({"t": ("time", *stored)}, {"time": ("time", DAYS[:3])})
    tas = ci.prepare(xr.decode_cf(source).t, "tas", "degC", missing=code)
    np.testing.assert_array_equal(tas.isnull(), [False, True, False])


@pytest.mark.parametrize("kind", [np.float32, np.float64])
@pytest.mark.parametrize("source", [np.float32, np.float64])
def test_code_between_two_stored_numbers_is_found(kind: Any, source: Any) -> None:
    # xarray stores 999.9 as 4999 or as 5000 steps of 0.2, depending on the types.
    packing = {"scale_factor": kind(0.2), "add_offset": kind(0), "_FillValue": np.int16(-1)}
    packing |= {"dtype": np.dtype("int16")}
    rain = xr.Variable("time", np.array([1, 999.9, 3], source), encoding=packing)
    stored = {"tp": encode_cf_variable(rain)}
    decoded = xr.decode_cf(xr.Dataset(stored, {"time": ("time", DAYS[:3])})).tp
    pr = ci.prepare(decoded, "pr", "mm", missing=999.9)
    np.testing.assert_allclose(pr, [1, np.nan, 3], atol=1e-5)


def test_missing_code_matches_rounded_and_integer_values() -> None:
    rounded = np.array([15, -999, 0], dtype="int16") * np.float32(0.1)
    pr = ci.prepare(rounded, "pr", "mm d-1", time=DAYS[:3], missing=-99.9)
    np.testing.assert_allclose(pr.values, [1.5, np.nan, 0], atol=1e-6)
    whole = np.array([1, -99, 0], dtype="int16")
    pr = ci.prepare(whole, "pr", "mm d-1", time=DAYS[:3], missing=-99)
    np.testing.assert_array_equal(pr.values, [1, np.nan, 0])
    # Only the code itself goes, not the values around it.
    near = ci.prepare(np.array([99.0, 98.999]), "hurs", "%", time=DAYS[:2], missing=99)
    np.testing.assert_array_equal(near.values, [np.nan, 98.999])


@pytest.mark.parametrize("missing", ["NA", np.nan, [-99, np.inf], True])
def test_missing_codes_are_finite_numbers(missing: Any) -> None:
    with pytest.raises(ValueError, match="missing: expected numbers such as -99, got"):
        ci.prepare(_create_table(), "pr", "mm d-1", missing=missing)


def test_lazy_grid_stays_lazy() -> None:
    values = xr.DataArray(
        np.full((5, 2), -99.0), {"time": TIME}, ("time", "x"), attrs={"units": "mm"}
    )
    pr = ci.prepare(values.chunk(), "pr", missing=-99)
    assert pr.chunks is not None
    assert pr.isnull().all()


@pytest.mark.parametrize(
    "index",
    [
        pd.RangeIndex(5),
        DAYS.strftime("%Y-%m-%d"),
        DAYS.to_period("D"),
        pd.Index([day.date() for day in DAYS]),
        pd.MultiIndex.from_product([DAYS, ["HUE"]]),
    ],
)
def test_table_needs_dates_in_its_index(index: Any) -> None:
    table = _create_table(index)
    for wrong in (table, table["HUE"], table.assign(date="2001-01-01")):
        with pytest.raises(ValueError, match="pr: no dates in the index of the table"):
            ci.prepare(wrong, "pr", "mm d-1")


def test_array_needs_dates() -> None:
    for time in (range(5), DAYS.strftime("%Y-%m-%d"), DAYS.date):
        with pytest.raises(ValueError, match=r"pr: no dates .*pd\.to_datetime"):
            ci.prepare(np.array(RAIN), "pr", "mm d-1", time=time)


def test_time_zone_and_empty_dates_are_errors() -> None:
    with pytest.raises(ValueError, match=r"pr: .*time zone.*tz_localize\(None\)"):
        ci.prepare(_create_table(DAYS.tz_localize("Asia/Ho_Chi_Minh")), "pr", "mm d-1")
    unread = pd.DatetimeIndex([*DAYS[:4], pd.NaT])
    with pytest.raises(ValueError, match="pr: .*empty date"):
        ci.prepare(_create_table(unread), "pr", "mm d-1")


@pytest.mark.parametrize(
    ("days", "message"),
    [
        (pd.date_range("2001-01-01", periods=5, freq="h"), ", got more than one value on 2001-01-01"),
        (pd.DatetimeIndex([*DAYS[:4], DAYS[1]]), ", got more than one value on 2001-01-02"),
        (pd.date_range("2001-01-01", periods=5, freq="MS"), "$"),
    ],
)
def test_values_must_be_daily(days: pd.DatetimeIndex, message: str) -> None:
    with pytest.raises(ValueError, match=f"^pr: expected daily data{message}"):
        ci.prepare(_create_table(days), "pr", "mm d-1")


# Midnight in a place with summer time, in UTC: one step has 23 hours.
SUMMER_TIME = pd.date_range("2001-03-23", periods=5, tz="Europe/Paris").tz_convert("UTC")
LATER_EACH_DAY = DAYS + pd.to_timedelta(range(5), unit="h")


@pytest.mark.parametrize("days", [SUMMER_TIME.tz_localize(None), LATER_EACH_DAY])
def test_hour_of_the_day_can_change(days: pd.DatetimeIndex) -> None:
    pr = ci.prepare(_create_table(days), "pr", "mm d-1")
    assert pr.sizes["time"] == 5
    np.testing.assert_array_equal(pr.sel(station="HUE").values, RAIN)


@pytest.mark.parametrize("dtype", ["timestamp[us][pyarrow]", "date32[pyarrow]"])
def test_dates_of_pyarrow_are_dates(dtype: Any) -> None:
    days = DAYS.to_series().astype(dtype).array
    expected = ci.prepare(_create_table(), "pr", "mm d-1")
    xr.testing.assert_identical(ci.prepare(_create_table(days), "pr", "mm d-1"), expected)
    pr = ci.prepare(np.array(RAIN), "pr", "mm d-1", time=days)
    assert pr.indexes["time"].equals(expected.indexes["time"])
    array = pd.Series(RAIN, pd.Index(days, name="time")).to_xarray()
    xr.testing.assert_identical(ci.prepare(array, "pr", "mm d-1"), pr)


def test_columns_must_be_stations_with_numbers() -> None:
    table = _create_table()
    with pytest.raises(ValueError, match=r"pr: column 'note' holds .*not numbers"):
        ci.prepare(table.assign(note="wet"), "pr", "mm d-1")
    for wrong in (table.astype(str), table > 1, table + 1j):
        with pytest.raises(ValueError, match=r"pr: column 'HUE' holds .*not numbers"):
            ci.prepare(wrong, "pr", "mm d-1")
        with pytest.raises(ValueError, match=r"pr: values are .*not numbers"):
            ci.prepare(wrong.to_numpy(), "pr", "mm d-1", time=DAYS)
    with pytest.raises(ValueError, match=r"pr: 2 levels of columns.*table\['rain'\]"):
        ci.prepare(pd.concat({"rain": table}, axis="columns"), "pr", "mm d-1")
    with pytest.raises(ValueError, match="pr: more than one column 'HUE'"):
        ci.prepare(table.set_axis(["HUE", "HUE"], axis="columns"), "pr", "mm d-1")
    # A table of one station with a column per variable is easy to give by mistake.
    several = table.set_axis(["pr", "tasmax"], axis="columns")
    with pytest.raises(ValueError, match=r"column 'pr' is a variable.*table\['pr'\]"):
        ci.prepare(several, "pr", "mm d-1")


def test_time_is_for_numpy_arrays() -> None:
    with pytest.raises(ValueError, match=r"time: .*pd\.date_range"):
        ci.prepare(np.array(RAIN), "pr", "mm d-1")
    table: Any
    for table in (_create_table(), xr.DataArray(_create_table())):
        with pytest.raises(ValueError, match="time: only for NumPy arrays"):
            ci.prepare(table, "pr", "mm d-1", time=DAYS)


def test_python_dates_and_other_calendars_are_dates() -> None:
    days = [dt.datetime(2001, 2, day) for day in (27, 28)]
    assert ci.prepare(np.ones(2), "q", "m3 s-1", time=days).sizes["time"] == 2
    noleap = xr.date_range("2004-02-28", periods=2, calendar="noleap", use_cftime=True)
    q = ci.prepare(np.ones(2), "q", "m3 s-1", time=noleap)
    assert q.time.dt.calendar == "noleap"
    assert q.sizes["time"] == 2


def test_units_and_values_are_checked() -> None:
    for wrong in (("rain", "mm"), 5, " "):
        units: Any = wrong
        with pytest.raises(ValueError, match="units: expected text such as 'mm d-1', got"):
            ci.prepare(_create_table(), "pr", units)
    with pytest.raises(ValueError, match=r"Missing pr units.*prepare"):
        ci.prepare(_create_table(), "pr")
    with pytest.raises(ValueError, match="Invalid pr units 'degC'"):
        ci.prepare(_create_table(), "pr", "degC")
    with pytest.raises(ValueError, match="tas outside .* at stations HUE, 007, first on"):
        ci.prepare(_create_table() + 290, "tas", "degC")
    # One series has no station to name, but it has a day.
    with pytest.raises(ValueError, match="precipitation .*, first on 2001-01-03$"):
        ci.prepare(np.array([1, 2, -99.0]), "pr", "mm d-1", time=DAYS[:3])


def test_variable_must_be_known_and_match_the_name() -> None:
    with pytest.raises(ValueError, match="Unknown variable 'rain'; choose from pr,"):
        ci.prepare(_create_table(), "rain", "mm d-1")
    coldest = _create_table()["HUE"].rename("tasmin")
    with pytest.raises(ValueError, match="Expected tasmax, got tasmin"):
        ci.prepare(coldest, "tasmax", "degC")


@pytest.mark.parametrize("data", [RAIN, {"HUE": RAIN}, 3.0, None])
def test_other_types_are_rejected(data: Any) -> None:
    name = type(data).__name__
    with pytest.raises(TypeError, match=f"pandas .*NumPy .*xarray.DataArray, got {name}$"):
        ci.prepare(data, "pr", "mm d-1")


def test_whole_dataset_is_rejected_with_its_variables() -> None:
    data: Any = xr.Dataset({"rain": ("time", RAIN)}, {"time": DAYS})
    with pytest.raises(TypeError, match="got Dataset; choose one of rain$"):
        ci.prepare(data, "pr", "mm d-1")


def test_every_variable_can_be_prepared() -> None:
    values = {
        "pr": ("mm", 5.0),
        "tasmax": ("K", 300.0),
        "tasmin": ("K", 290.0),
        "tas": ("degC", 25.0),
        "hurs": ("1", 0.8),
        "q": ("l s-1", 1500.0),
        "vpd_hourly": ("hPa", 15.0),
        "heat_index_hourly": ("degC", 41.0),
    }
    units = {}
    for name, (unit, value) in values.items():
        units[name] = ci.prepare(np.full(5, value), name, unit, time=DAYS).units
    assert units == {
        "pr": "mm d-1",
        "tasmax": "degC",
        "tasmin": "degC",
        "tas": "degC",
        "hurs": "%",
        "q": "m3 s-1",
        "vpd_hourly": "kPa",
        "heat_index_hourly": "degC",
    }
