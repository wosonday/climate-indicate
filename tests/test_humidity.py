"""Tests for humidity indices: mean relative humidity, VPD and Heat Index."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from dask.callbacks import Callback

from climate_indicate.indices.humidity import (
    calculate_heat_index,
    calculate_hurs_mean,
    calculate_vpd,
)


def _daily_array(
    values: np.ndarray | list[float],
    time: pd.DatetimeIndex | xr.CFTimeIndex,
    name: str,
    units: str,
) -> xr.DataArray:
    return xr.DataArray(
        np.asarray(values, dtype=float),
        dims="time",
        coords={"time": time},
        name=name,
        attrs={"units": units},
    )


def _constant_array(
    value: float,
    time: pd.DatetimeIndex | xr.CFTimeIndex,
    name: str,
    units: str,
) -> xr.DataArray:
    return _daily_array(np.full(len(time), value, dtype=float), time, name, units)


def test_hurs_mean_hand_calculated_and_missing_days() -> None:
    time = xr.date_range("2001-01-01", "2001-04-26", freq="D")
    jan = np.arange(50.0, 81.0)  # 31 days, mean 65.0
    feb = np.full(28, 70.0)
    feb[:3] = np.nan  # 3 missing days: kept
    mar = np.full(31, 80.0)
    mar[:4] = np.nan  # 4 missing days: NaN
    apr = np.full(26, 60.0)  # partial month, 4 days absent: NaN
    hurs = _daily_array(np.concatenate([jan, feb, mar, apr]), time, "hurs", "%")

    out = calculate_hurs_mean(hurs)
    assert out["hurs_mean"].attrs["units"] == "%"
    assert out["hurs_mean_missing_days"].attrs["units"] == "d"
    assert out["hurs_mean_missing_days"].values.tolist() == [0, 3, 4, 4]
    assert out["hurs_mean"].values[0] == pytest.approx(65.0)
    assert out["hurs_mean"].values[1] == pytest.approx(70.0)
    assert np.isnan(out["hurs_mean"].values[2])
    assert np.isnan(out["hurs_mean"].values[3])


def test_hurs_mean_partial_last_month_with_three_absent_days_is_kept() -> None:
    time = xr.date_range("2001-04-01", "2001-04-27", freq="D")
    hurs = _constant_array(62.0, time, "hurs", "%")

    out = calculate_hurs_mean(hurs)
    assert out["hurs_mean_missing_days"].values.tolist() == [3]
    assert out["hurs_mean"].values == pytest.approx([62.0])


def test_vpd_known_values() -> None:
    time = xr.date_range("2001-01-01", "2001-01-31", freq="D")
    tas = _constant_array(25.0, time, "tas", "degC")

    saturated = calculate_vpd(tas, _constant_array(100.0, time, "hurs", "%"))
    assert saturated["vpd"].attrs["units"] == "kPa"
    assert saturated["vpd_missing_days"].attrs["units"] == "d"
    assert saturated["vpd_missing_days"].values.tolist() == [0]
    assert saturated["vpd"].values == pytest.approx([0.0], abs=1e-9)

    humid = calculate_vpd(tas, _constant_array(80.0, time, "hurs", "%"))
    assert humid["vpd"].values == pytest.approx([0.634], abs=0.002)


def test_vpd_averages_daily_values_not_mean_temperature() -> None:
    time = xr.date_range("2001-04-01", "2001-04-30", freq="D")
    hurs = _constant_array(50.0, time, "hurs", "%")
    alternating_tas = _daily_array([20.0, 35.0] * 15, time, "tas", "degC")
    mean_tas = _constant_array(27.5, time, "tas", "degC")

    vpd_daily = float(calculate_vpd(alternating_tas, hurs)["vpd"].item())
    vpd_at_mean = float(calculate_vpd(mean_tas, hurs)["vpd"].item())
    assert vpd_daily > vpd_at_mean + 0.05


def test_vpd_missing_days_count_either_input() -> None:
    time = xr.date_range("2001-01-01", "2001-02-28", freq="D")
    tas = _constant_array(25.0, time, "tas", "degC")
    hurs = _constant_array(80.0, time, "hurs", "%")
    tas[0:2] = np.nan
    hurs[2] = np.nan  # Jan: 3 missing days combined -> kept
    tas[31:33] = np.nan
    hurs[33:35] = np.nan  # Feb: 4 missing days combined -> NaN

    out = calculate_vpd(tas, hurs)
    assert out["vpd_missing_days"].values.tolist() == [3, 4]
    assert out["vpd"].values[0] == pytest.approx(0.634, abs=0.002)
    assert np.isnan(out["vpd"].values[1])


def test_heat_index_known_value_and_exact_threshold() -> None:
    time = xr.date_range("2001-01-01", "2001-12-31", freq="D")
    tas_values = np.full(len(time), 25.0)
    tas_values[100:110] = 35.0
    tas = _daily_array(tas_values, time, "tas", "degC")
    hurs = _constant_array(80.0, time, "hurs", "%")

    out = calculate_heat_index(tas, hurs)
    assert out["heat_index_max"].attrs["units"] == "degC"
    assert out["heat_index_days"].attrs["units"] == "d"
    assert out["heat_index_missing_days"].attrs["units"] == "d"
    assert out["heat_index_missing_days"].values.tolist() == [0]
    computed_max = float(out["heat_index_max"].item())
    assert computed_max == pytest.approx(56.55, abs=0.01)
    assert float(out["heat_index_days"].item()) == 10.0

    exact = calculate_heat_index(tas, hurs, threshold=computed_max)
    assert float(exact["heat_index_days"].item()) == 10.0


def test_heat_index_cold_days_are_valid_and_always_cold_year() -> None:
    time = xr.date_range("2001-01-01", "2002-12-31", freq="D")
    tas_values = np.full(len(time), 15.0)
    tas_values[180:195] = 35.0  # 15 hot days in 2001; 2002 stays at 15 degC
    tas = _daily_array(tas_values, time, "tas", "degC")
    hurs = _constant_array(80.0, time, "hurs", "%")

    out = calculate_heat_index(tas, hurs)
    assert out["heat_index_missing_days"].values.tolist() == [0, 0]
    assert out["heat_index_max"].values[0] == pytest.approx(56.55, abs=0.01)
    assert out["heat_index_days"].values[0] == 15.0
    assert np.isnan(out["heat_index_max"].values[1])
    assert out["heat_index_days"].values[1] == 0.0


def test_heat_index_missing_humidity_threshold() -> None:
    time = xr.date_range("2001-01-01", "2002-12-31", freq="D")
    tas = _constant_array(35.0, time, "tas", "degC")
    hurs = _constant_array(80.0, time, "hurs", "%")
    hurs[:15] = np.nan  # 2001: 15 missing days -> kept
    hurs[365 : 365 + 16] = np.nan  # 2002: 16 missing days -> NaN

    out = calculate_heat_index(tas, hurs)
    assert out["heat_index_missing_days"].values.tolist() == [15, 16]
    assert out["heat_index_max"].values[0] == pytest.approx(56.55, abs=0.01)
    assert out["heat_index_days"].values[0] == 350.0
    assert np.isnan(out["heat_index_max"].values[1])
    assert np.isnan(out["heat_index_days"].values[1])


def test_mismatched_time_axes_and_grids_raise() -> None:
    time_a = xr.date_range("2001-01-01", "2001-01-31", freq="D")
    time_b = xr.date_range("2001-01-02", "2001-02-01", freq="D")
    tas_a = _constant_array(25.0, time_a, "tas", "degC")
    hurs_b = _constant_array(80.0, time_b, "hurs", "%")

    with pytest.raises(ValueError, match="align"):
        calculate_vpd(tas_a, hurs_b)
    with pytest.raises(ValueError, match="align"):
        calculate_heat_index(tas_a, hurs_b)

    tas_grid = tas_a.expand_dims(lat=[0.0, 1.0])
    hurs_grid = _constant_array(80.0, time_a, "hurs", "%").expand_dims(lat=[0.0, 2.0])
    with pytest.raises(ValueError, match="different 'lat'"):
        calculate_vpd(tas_grid, hurs_grid)
    with pytest.raises(ValueError, match="different 'lat'"):
        calculate_heat_index(tas_grid, hurs_grid)

    hurs_other_dim = _constant_array(80.0, time_a, "hurs", "%").expand_dims(
        station=["ST1"]
    )
    with pytest.raises(ValueError, match="dimensions"):
        calculate_vpd(tas_grid, hurs_other_dim)


def test_units_and_humidity_bounds() -> None:
    time = xr.date_range("2001-01-01", "2001-01-31", freq="D")
    tas_k = _constant_array(298.15, time, "tas", "K")
    tas_c = _constant_array(25.0, time, "tas", "degC")
    hurs_ok = _constant_array(80.0, time, "hurs", "%")

    with pytest.raises(ValueError, match="degC"):
        calculate_vpd(tas_k, hurs_ok)
    with pytest.raises(ValueError, match="degC"):
        calculate_heat_index(tas_k, hurs_ok)

    hurs_high = _constant_array(106.0, time, "hurs", "%")
    with pytest.raises(ValueError, match="humidity"):
        calculate_hurs_mean(hurs_high)
    with pytest.raises(ValueError, match="humidity"):
        calculate_vpd(tas_c, hurs_high)
    with pytest.raises(ValueError, match="humidity"):
        calculate_heat_index(tas_c, hurs_high)

    hurs_104 = _constant_array(104.0, time, "hurs", "%")
    assert calculate_hurs_mean(hurs_104)["hurs_mean"].values == pytest.approx([100.0])
    assert calculate_vpd(tas_c, hurs_104)["vpd"].values == pytest.approx(
        [0.0], abs=1e-9
    )

    year_time = xr.date_range("2001-01-01", "2001-12-31", freq="D")
    hot_tas = _constant_array(35.0, year_time, "tas", "degC")
    xr.testing.assert_allclose(
        calculate_heat_index(hot_tas, _constant_array(104.0, year_time, "hurs", "%")),
        calculate_heat_index(hot_tas, _constant_array(100.0, year_time, "hurs", "%")),
    )


@pytest.mark.parametrize("month", [0, 13])
def test_heat_index_invalid_year_start_month_raises(month: int) -> None:
    time = xr.date_range("2001-01-01", "2001-12-31", freq="D")
    tas = _constant_array(25.0, time, "tas", "degC")
    hurs = _constant_array(80.0, time, "hurs", "%")
    with pytest.raises(ValueError, match="year_start_month"):
        calculate_heat_index(tas, hurs, year_start_month=month)


def test_heat_index_november_year_start() -> None:
    time = xr.date_range("2001-01-01", "2002-12-31", freq="D")
    tas = _constant_array(35.0, time, "tas", "degC")
    hurs = _constant_array(80.0, time, "hurs", "%")

    out = calculate_heat_index(tas, hurs, year_start_month=11)
    assert out["heat_index_max"].time.dt.strftime("%Y-%m-%d").values.tolist() == [
        "2000-11-01",
        "2001-11-01",
        "2002-11-01",
    ]
    assert np.isnan(out["heat_index_max"].values[0])
    assert out["heat_index_max"].values[1] == pytest.approx(56.55, abs=0.01)
    assert np.isnan(out["heat_index_max"].values[2])
    assert np.isnan(out["heat_index_days"].values[0])
    assert out["heat_index_days"].values[1] == 365.0
    assert np.isnan(out["heat_index_days"].values[2])


def test_noleap_calendar() -> None:
    time = xr.date_range(
        "2004-01-01", "2004-12-31", freq="D", calendar="noleap", use_cftime=True
    )
    tas = _constant_array(35.0, time, "tas", "degC")
    hurs = _constant_array(80.0, time, "hurs", "%")

    hurs_out = calculate_hurs_mean(hurs)
    vpd_out = calculate_vpd(tas, hurs)
    hi_out = calculate_heat_index(tas, hurs)

    assert hurs_out.time.dt.calendar == "noleap"
    assert vpd_out.time.dt.calendar == "noleap"
    assert hi_out.time.dt.calendar == "noleap"
    assert hurs_out["hurs_mean_missing_days"].values.tolist() == [0] * 12
    assert vpd_out["vpd_missing_days"].values.tolist() == [0] * 12
    assert hi_out["heat_index_missing_days"].values.tolist() == [0]
    assert hi_out["heat_index_days"].values.tolist() == [365.0]


def test_dask_equals_memory_and_stays_lazy() -> None:
    time = xr.date_range("2001-01-01", "2002-12-31", freq="D")
    tas_st1 = _constant_array(35.0, time, "tas", "degC")
    tas_st2 = _constant_array(25.0, time, "tas", "degC")
    hurs_st1 = _constant_array(80.0, time, "hurs", "%")
    hurs_st2 = _constant_array(70.0, time, "hurs", "%")
    tas = xr.concat([tas_st1, tas_st2], dim="station").assign_coords(
        station=["ST1", "ST2"]
    )
    hurs = xr.concat([hurs_st1, hurs_st2], dim="station").assign_coords(
        station=["ST1", "ST2"]
    )
    tas_lazy = tas.chunk({"time": 180, "station": 1})
    hurs_lazy = hurs.chunk({"time": 180, "station": 1})

    def reject_compute(_graph: object) -> None:
        pytest.fail("Building humidity indices must stay lazy")

    with Callback(start=reject_compute):
        lazy_hurs = calculate_hurs_mean(hurs_lazy)
        lazy_vpd = calculate_vpd(tas_lazy, hurs_lazy)
        lazy_hi = calculate_heat_index(tas_lazy, hurs_lazy)

    for dataset in (lazy_hurs, lazy_vpd, lazy_hi):
        for variable in dataset.data_vars.values():
            assert variable.chunks is not None

    xr.testing.assert_allclose(lazy_hurs.compute(), calculate_hurs_mean(hurs))
    xr.testing.assert_allclose(lazy_vpd.compute(), calculate_vpd(tas, hurs))
    xr.testing.assert_allclose(lazy_hi.compute(), calculate_heat_index(tas, hurs))


def test_vpd_is_mean_of_daily_values() -> None:
    time = xr.date_range("2001-01-01", periods=30, freq="D")

    def create(values: np.ndarray, units: str) -> xr.DataArray:
        return xr.DataArray(
            values, dims="time", coords={"time": time}, attrs={"units": units}
        )

    hurs = create(np.full(30, 60.0), "%")
    cool, warm, mixed = (
        calculate_vpd(create(np.resize(days, 30), "degC"), hurs).vpd.item()
        for days in ([20.0], [35.0], [20.0, 35.0])
    )
    assert mixed == pytest.approx((cool + warm) / 2)
    above = calculate_heat_index(
        create(np.full(30, 35.0), "degC"), hurs, threshold=99.0
    )
    assert above.heat_index_missing_days.item() == 335


def test_hourly_values_are_added_beside_the_daily_result() -> None:
    time = xr.date_range("2001-01-01", "2001-12-31", freq="D")
    tas = _constant_array(30, time, "tas", "degC")
    hurs = _constant_array(70, time, "hurs", "%")
    vpd = _constant_array(2.5, time, "vpd_hourly", "kPa")
    vpd[:4] = np.nan  # too many missing days, in the hourly result only
    heat = _constant_array(40, time, "heat_index_hourly", "degC").chunk(time=100)
    heat[10:13] = 45

    monthly = calculate_vpd(tas, hurs, vpd)
    xr.testing.assert_identical(
        monthly[["vpd", "vpd_missing_days"]], calculate_vpd(tas, hurs)
    )
    assert np.isnan(monthly.vpd_hourly[0])
    assert monthly.vpd_hourly_missing_days[0] == 4
    np.testing.assert_allclose(monthly.vpd_hourly[1:], 2.5)

    yearly = calculate_heat_index(tas, hurs, heat_index_hourly=heat).load()
    main = calculate_heat_index(tas, hurs)
    xr.testing.assert_identical(yearly[list(main.data_vars)], main)
    assert yearly.heat_index_hourly_max.item() == 45
    assert yearly.heat_index_hourly_days.item() == 3


@pytest.mark.parametrize(
    ("value", "units", "message"),
    [(2500, "kPa", "vpd_hourly"), (-1, "kPa", "vpd_hourly"), (25, "hPa", "units")],
)
def test_wrong_hourly_vpd_stops(value: float, units: str, message: str) -> None:
    time = xr.date_range("2001-01-01", "2001-01-31", freq="D")
    tas = _constant_array(30, time, "tas", "degC")
    hurs = _constant_array(70, time, "hurs", "%")
    with pytest.raises(ValueError, match=message):
        calculate_vpd(tas, hurs, _constant_array(value, time, "vpd_hourly", units))


def test_hourly_values_must_share_the_days() -> None:
    time = xr.date_range("2001-01-01", "2001-01-31", freq="D")
    tas = _constant_array(30, time, "tas", "degC")
    hurs = _constant_array(70, time, "hurs", "%")
    with pytest.raises(ValueError, match="align|index|days"):
        calculate_vpd(tas, hurs, _constant_array(2, time[1:], "vpd_hourly", "kPa"))
    late = _constant_array(40, time[1:], "heat_index_hourly", "degC")
    with pytest.raises(ValueError, match="align|index|days"):
        calculate_heat_index(tas, hurs, heat_index_hourly=late)
    gap = _constant_array(40, time, "heat_index_hourly", "degC").drop_isel(time=5)
    with pytest.raises(ValueError, match="continuous daily"):
        calculate_heat_index(tas, hurs, heat_index_hourly=gap)
    fahrenheit = _constant_array(104, time, "heat_index_hourly", "degC")
    with pytest.raises(ValueError, match="heat_index_hourly"):
        calculate_heat_index(tas, hurs, heat_index_hourly=fahrenheit).load()


@pytest.mark.parametrize(("missing", "kept"), [(15, True), (16, False)])
def test_hourly_heat_index_missing_day_limit(missing: int, kept: bool) -> None:
    time = xr.date_range("2001-01-01", "2001-12-31", freq="D")
    tas = _constant_array(30, time, "tas", "degC")
    hurs = _constant_array(70, time, "hurs", "%")
    heat = _constant_array(42, time, "heat_index_hourly", "degC")
    heat[:missing] = np.nan
    out = calculate_heat_index(tas, hurs, heat_index_hourly=heat)
    assert out.heat_index_hourly_days.notnull().item() is kept
    assert out.heat_index_days.notnull().item()


FRACTIONS = "never exceed 1.5% and may be fractions"
HUMIDITY_CHUNKS = [None, {"time": 7}, {"time": -1, "station": 1}, {"time": 1, "station": 2}]


def _create_stations(name: str, units: str, **values: float) -> xr.DataArray:
    time = xr.date_range("2001-01-01", "2001-12-31", freq="D")
    series = [_constant_array(value, time, name, units) for value in values.values()]
    return xr.concat(series, dim="station").assign_coords(station=list(values))


@pytest.mark.parametrize("chunks", HUMIDITY_CHUNKS)
def test_fraction_labelled_as_percent_is_found(chunks: dict[str, int] | None) -> None:
    tas = _create_stations("tas", "degC", A=25, B=25)
    hurs = _create_stations("hurs", "%", A=80, B=0.8)
    hurs[:, ::5] = np.nan
    if chunks is not None:
        hurs = hurs.chunk(chunks)
    with pytest.raises(ValueError, match=FRACTIONS):
        calculate_hurs_mean(hurs).compute()
    with pytest.raises(ValueError, match=FRACTIONS):
        calculate_vpd(tas, hurs).compute()
    with pytest.raises(ValueError, match=FRACTIONS):
        calculate_heat_index(tas.chunk(time=100), hurs).compute()


@pytest.mark.parametrize("chunks", HUMIDITY_CHUNKS)
def test_very_dry_days_and_empty_stations_are_accepted(
    chunks: dict[str, int] | None,
) -> None:
    hurs = _create_stations("hurs", "%", A=1, B=np.nan)
    hurs[0, 200:] = 40
    result = calculate_hurs_mean(hurs if chunks is None else hurs.chunk(chunks)).compute()
    assert result.hurs_mean[0, 0] == 1
    assert result.hurs_mean[1].isnull().all()


@pytest.mark.parametrize(
    ("warm", "humid"), [(36.9, 40.0), (33.3, 70.1), (30.3, 87.4), (30.3, 97.9)]
)
def test_heat_index_at_the_threshold_counts_in_float32(warm: float, humid: float) -> None:
    time = xr.date_range("2001-01-01", "2001-12-31", freq="D")
    tas = _constant_array(warm, time, "tas", "degC")
    hurs = _constant_array(humid, time, "hurs", "%")
    limit = calculate_heat_index(tas, hurs).heat_index_max.item()
    single = calculate_heat_index(tas.astype("float32"), hurs.astype("float32"), limit)
    assert single.heat_index_days.item() == 365
    assert calculate_heat_index(tas, hurs, limit + 1e-3).heat_index_days.item() == 0
