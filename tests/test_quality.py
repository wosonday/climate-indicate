from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from dask.callbacks import Callback

from climate_indicate.quality import (
    align_exact,
    calculate_valid_fraction,
    check_reference_coverage,
    check_units,
    count_missing_days,
    standardize_daily_time,
    standardize_humidity,
    standardize_precipitation,
    standardize_temperature,
    validate_humidity_values,
    validate_temperature_values,
)


def daily(
    values: list[float] | np.ndarray, start: str = "2001-01-01", units: str = "mm d-1"
) -> xr.DataArray:
    time = pd.date_range(start, periods=len(values))
    return xr.DataArray(
        np.asarray(values, float),
        dims="time",
        coords={"time": time},
        attrs={"units": units},
        name="pr",
    )


def test_flux_becomes_depth_rate() -> None:
    out = standardize_precipitation(daily([1 / 86400], units="kg m-2 s-1"))
    assert out.values == pytest.approx([1.0])
    assert out.attrs["units"] == "mm d-1"


def test_missing_units_raise() -> None:
    da = daily([1.0])
    del da.attrs["units"]
    with pytest.raises(ValueError, match="units"):
        standardize_precipitation(da)


def test_declared_units_fill_missing_attribute() -> None:
    da = daily([1.0])
    del da.attrs["units"]
    assert standardize_precipitation(da, "mm d-1").values == pytest.approx([1.0])


@pytest.mark.parametrize("units", ["var_unit", "mm/(day"])
def test_declared_units_replace_unparseable_file_units(units: str) -> None:
    da = daily([1 / 86400], units=units)
    out = standardize_precipitation(da, "kg m-2 s-1")
    assert out.values == pytest.approx([1.0])
    assert out.attrs["units"] == "mm d-1"


def test_unparseable_file_units_without_declaration_raise() -> None:
    with pytest.raises(ValueError, match="var_unit"):
        standardize_precipitation(daily([1.0], units="var_unit"))


@pytest.mark.parametrize("units", ["var_unit", "mm/(day", "m3 s-1", "degC"])
def test_invalid_declared_units_raise(units: str) -> None:
    with pytest.raises(ValueError, match="units") as error:
        standardize_precipitation(daily([1.0]).drop_attrs(), units)
    assert units in str(error.value)


@pytest.mark.parametrize("units", ["m3 s-1", "degC"])
@pytest.mark.parametrize("declared", [None, "mm d-1"])
def test_wrong_file_dimension_raises(units: str, declared: str | None) -> None:
    with pytest.raises(ValueError, match=units):
        standardize_precipitation(daily([1.0], units=units), declared)


@pytest.mark.parametrize(
    ("units", "value"), [("mm", 5.0), ("cm", 0.5), ("m", 0.005), ("kg m-2", 5.0)]
)
def test_rain_amount_is_the_total_of_its_day(units: str, value: float) -> None:
    from_file = standardize_precipitation(daily([value], units=units))
    declared = standardize_precipitation(daily([value]).drop_attrs(), units)
    for out in (from_file, declared):
        assert out.values == pytest.approx([5.0])
        assert out.attrs["units"] == "mm d-1"


def test_declared_rate_agrees_with_an_amount_in_the_file() -> None:
    rain = daily([5.0], units="mm")
    assert standardize_precipitation(rain, "mm d-1").item() == pytest.approx(5)
    with pytest.raises(ValueError, match="file units m conflict"):
        standardize_precipitation(daily([5.0], units="m"), "mm d-1")


def test_depth_labelled_as_flux_is_found() -> None:
    with pytest.raises(ValueError, match="outside .* 3000 mm d-1"):
        standardize_precipitation(daily([0.0, 5.0], units="kg m-2 s-1"))


@pytest.mark.parametrize("value", [np.inf, -np.inf, 3001.0])
def test_impossible_precipitation_names_affected_stations(value: float) -> None:
    pr = xr.DataArray(
        [[np.nan, value, value]],
        dims=("time", "station"),
        coords={"station": ["ST01", "ST02", "ST03"]},
        attrs={"units": "mm d-1"},
    ).chunk(station=1)
    with pytest.raises(ValueError, match="outside .*ST02, ST03") as error:
        standardize_precipitation(pr)
    assert "ST01" not in str(error.value)


def test_missing_code_raises() -> None:
    with pytest.raises(ValueError, match="outside -0.01"):
        standardize_precipitation(daily([1.0, -99.0]))


def test_missing_code_names_the_station() -> None:
    da = daily([-99.0]).expand_dims(station=["ST07"], axis=1)
    with pytest.raises(ValueError, match="ST07"):
        standardize_precipitation(da)


def test_missing_code_names_only_the_affected_station() -> None:
    da = xr.DataArray(
        [[1.0, -99.0], [2.0, 3.0]],
        dims=("time", "station"),
        coords={"station": ["ST01", "ST02"]},
        attrs={"units": "mm d-1"},
    )
    with pytest.raises(ValueError, match="ST02") as error:
        standardize_precipitation(da)
    assert "ST01" not in str(error.value)


def test_negative_flux_is_detected_after_conversion() -> None:
    with pytest.raises(ValueError, match="outside -0.01"):
        standardize_precipitation(daily([-1 / 86400], units="kg m-2 s-1"))


def test_standardized_precipitation_stays_lazy() -> None:
    da = daily([1 / 86400, 0.0], units="kg m-2 s-1").chunk(time=1)
    computations: list[object] = []
    with Callback(start=computations.append):
        out = standardize_precipitation(da)
    assert len(computations) == 1
    assert out.chunks is not None
    assert out.values == pytest.approx([1.0, 0.0])


def test_equivalent_unit_spelling_is_accepted() -> None:
    assert standardize_precipitation(
        daily([1.0], units="mm/day"), "mm d-1"
    ).values == pytest.approx([1.0])


def test_conflicting_units_raise() -> None:
    with pytest.raises(ValueError, match="kg m-2 s-1"):
        standardize_precipitation(daily([1.0], units="kg m-2 s-1"), "mm d-1")


def test_tiny_negative_becomes_zero() -> None:
    assert standardize_precipitation(daily([-1e-9])).values.tolist() == [0.0]


def test_absent_day_becomes_nan() -> None:
    out = standardize_daily_time(daily([1.0, 2.0, 3.0]).isel(time=[0, 2]))
    assert out.sizes["time"] == 3
    assert np.isnan(out.values[1])


def test_duplicate_day_raises() -> None:
    with pytest.raises(ValueError, match="2001-01-01"):
        standardize_daily_time(daily([1.0, 2.0]).isel(time=[0, 0, 1]))


def test_unsorted_noleap_noons_become_midnights() -> None:
    times = xr.date_range(
        "2000-02-28T12:00:00", periods=3, calendar="noleap", use_cftime=True
    )
    da = xr.DataArray([3.0, 1.0], dims="time", coords={"time": times[[2, 0]]})
    out = standardize_daily_time(da)
    assert out.time.dt.calendar == "noleap"
    assert out.time.dt.day.values.tolist() == [28, 1, 2]
    assert out.time.dt.hour.values.tolist() == [0, 0, 0]
    np.testing.assert_equal(out.values, [1, np.nan, 3])


def test_valid_fraction_across_a_leap_year() -> None:
    da = daily(np.ones(365 + 366 + 365), start="1999-01-01")
    da.attrs["long_name"] = "Daily precipitation"
    da[da.time.dt.dayofyear == 60] = np.nan
    out = calculate_valid_fraction(da, "YS-JAN")
    assert out.attrs == {"units": "1"}
    assert out.values == pytest.approx([364 / 365, 365 / 366, 364 / 365])


@pytest.mark.parametrize(
    ("calendar", "end"),
    [("standard", "2010-12-31"), ("noleap", "2010-12-31"), ("360_day", "2010-12-30")],
)
def test_exact_reference_coverage(calendar: str, end: str) -> None:
    time = xr.date_range("1981-01-01", end, freq="D", calendar=calendar)
    pr = xr.DataArray(np.ones(len(time)), dims="time", coords={"time": time})
    check_reference_coverage(pr, (1981, 2010))
    with pytest.raises(ValueError, match="1981.*2010"):
        check_reference_coverage(pr.isel(time=slice(None, -1)), (1981, 2010))


def test_valid_fraction_counts_days_outside_the_record() -> None:
    da = daily(np.ones(20), start="2001-01-12")
    da[0] = np.nan
    assert calculate_valid_fraction(da, "MS").values == pytest.approx([19 / 31])


def test_valid_fraction_uses_source_calendar_and_year_start() -> None:
    time = xr.date_range("2003-11-01", "2004-10-31", calendar="noleap", use_cftime=True)
    da = xr.DataArray(np.ones(365), dims="time", coords={"time": time})
    out = calculate_valid_fraction(da, "YS-NOV")
    assert out.values.tolist() == [1.0]
    assert (out.time.dt.year.item(), out.time.dt.month.item()) == (2003, 11)


def test_count_missing_days_includes_partial_year() -> None:
    da = daily([1.0] * 365 + [np.nan] + [1.0] * 9)
    assert count_missing_days(da, "YS-JAN").values.tolist() == [0, 356]
    assert count_missing_days(da, "MS").values.tolist() == [0] * 12 + [22]


def test_check_units() -> None:
    check_units(daily([1.0], units="degC"), "degC")
    with pytest.raises(ValueError, match="degC"):
        check_units(daily([1.0], units="K"), "degC")


@pytest.mark.parametrize("bad", [-91.0, 61.0, 290.0, np.inf])
@pytest.mark.parametrize("use_dask", [False, True])
def test_temperature_outside_range_raises(bad: float, use_dask: bool) -> None:
    da = daily([20.0, bad, np.nan], units="degC")
    with pytest.raises(ValueError, match="temperature"):
        validate_temperature_values(da.chunk() if use_dask else da).compute()


def test_humidity_range() -> None:
    out = validate_humidity_values(daily([0.0, 100.0, 104.0, np.nan], units="%"))
    np.testing.assert_array_equal(out, [0, 100, 100, np.nan])
    assert out.attrs["units"] == "%"
    for bad in (-1.0, 106.0):
        with pytest.raises(ValueError, match="humidity"):
            validate_humidity_values(daily([bad], units="%"))


@pytest.mark.parametrize("units", ["K", "var_unit"])
def test_standardize_kelvin(units: str) -> None:
    out = standardize_temperature(daily([290.0], units=units), "tasmax", "K")
    assert out.name == "tasmax"
    assert out.attrs["units"] == "degC"
    assert out.values == pytest.approx([16.85])


@pytest.mark.parametrize(
    ("units", "declared"),
    [("", None), ("bogus", None), ("mm", "K"), ("K", "degC"), ("K", "bogus")],
)
def test_invalid_temperature_units(units: str, declared: str | None) -> None:
    with pytest.raises(ValueError, match="units"):
        standardize_temperature(daily([290.0], units=units), "tas", declared)


def test_declared_celsius_out_of_range_names_variable() -> None:
    with pytest.raises(ValueError, match="tasmin"):
        standardize_temperature(daily([290.0]).drop_attrs().chunk(), "tasmin", "degC")


@pytest.mark.parametrize("units", ["%", "percent"])
def test_fraction_mislabeled_as_percent(units: str) -> None:
    with pytest.raises(ValueError, match="hurs"):
        standardize_humidity(daily([0.8, 1.5, np.nan], units=units).chunk(time=1))


def test_fraction_to_percent_and_all_missing() -> None:
    out = standardize_humidity(daily([0.005, 0.8, 1.03], units="var_unit"), "1")
    assert out.name == "hurs"
    assert out.attrs["units"] == "%"
    assert out.values == pytest.approx([0.5, 80, 100])
    assert standardize_humidity(daily([0.005], units="1")).item() == 0.5
    assert np.isnan(standardize_humidity(daily([np.nan], units="%").chunk()).values[0])


@pytest.mark.parametrize("humidity", [True, False])
def test_reading_checks_values_once_and_keeps_lazy_data(humidity: bool) -> None:
    da = daily([0.5, 20.0, np.nan], units="%" if humidity else "degC").chunk(time=1)
    computations: list[object] = []
    with Callback(start=computations.append):
        out = (
            standardize_humidity(da) if humidity else standardize_temperature(da, "tas")
        )
    assert len(computations) == 1
    assert out.chunks is not None


def test_align_exact_checks_curvilinear_grid() -> None:
    lat = xr.DataArray([[10.0, 11.0]], dims=("y", "x"))
    first = daily([1.0, 2.0]).expand_dims(y=1, x=2).assign_coords(lat=lat)
    align_exact(first, first.transpose("x", "time", "y"))
    with pytest.raises(ValueError, match="lat"):
        align_exact(first, first.assign_coords(lat=lat + 10))
    renamed = first.rename(lat="latitude")
    align_exact(first, renamed)
    with pytest.raises(ValueError, match="lat"):
        align_exact(first, renamed.assign_coords(latitude=lat[:, ::-1]))
    with pytest.raises(ValueError, match="dimensions"):
        align_exact(first, daily([1.0, 2.0]))
    # The same name on other dimensions; no position outside the domain of the model.
    with pytest.raises(ValueError, match="different 'lat'"):
        align_exact(first, first.assign_coords(lat=lat[0]))
    outside = first.assign_coords(lat=lat.where(lat < 11))
    align_exact(outside, outside.copy())


def test_fraction_at_one_station_is_found() -> None:
    hurs = xr.concat(
        [daily([0.8, 0.7], units="%"), daily([80.0, 70.0], units="%")], dim="station"
    ).assign_coords(station=["A", "B"])
    with pytest.raises(ValueError, match="fractions at stations A$"):
        standardize_humidity(hurs)


def test_fraction_in_one_grid_cell_is_found() -> None:
    hurs = xr.concat([daily([0.8], units="%"), daily([80.0], units="%")], dim="lon")
    with pytest.raises(ValueError, match="fractions"):
        standardize_humidity(hurs)


def _create_curvilinear(name: str, cells: list[float]) -> xr.DataArray:
    grid = daily([1.0, 2.0]).expand_dims(x=len(cells), axis=1)
    return grid.assign_coords({name: ("x", cells)})


def test_align_exact_needs_coordinates_it_can_compare() -> None:
    first = _create_curvilinear("lat", [10.0, 20.0])
    with pytest.raises(ValueError, match="lat and nav_lat.*same names or drop"):
        align_exact(first, _create_curvilinear("nav_lat", [20.0, 10.0]))
    align_exact(first, first.drop_vars("lat"))
    # Labels of the cells are enough, whatever else the arrays carry.
    labels = {"x": ["a", "b"]}
    other = _create_curvilinear("area", [5.0, 6.0]).assign_coords(labels)
    align_exact(first.assign_coords(labels), other)


def test_align_exact_compares_coordinates_of_any_name() -> None:
    first = _create_curvilinear("nav_lat", [10.0, 20.0])
    align_exact(first, first.copy())
    with pytest.raises(ValueError, match="different 'nav_lat'"):
        align_exact(first, _create_curvilinear("nav_lat", [20.0, 10.0]))
    # Elevations from two sources may differ on the same cells.
    cells = _create_curvilinear("lat", [10.0, 20.0]).assign_coords(lon=("x", [105.0, 105.0]))
    align_exact(cells.assign_coords(elev=("x", [1, 2])), cells.assign_coords(elev=("x", [1, 3])))


@pytest.mark.parametrize("codes", [["HUE", "HNI"], [2**53, 2**53 + 1]])
def test_station_codes_must_be_equal(codes: list[Any]) -> None:
    first = _create_curvilinear("lat", [16.0, 21.0]).drop_vars("lat")
    first = first.assign_coords(code=("x", codes))
    align_exact(first, first.copy())
    with pytest.raises(ValueError, match="different 'code'"):
        align_exact(first, first.isel(x=[1, 0]))
    with pytest.raises(ValueError, match="cells by code and station_id; "):
        align_exact(first, first.isel(x=[1, 0]).rename(code="station_id"))


def test_station_numbers_in_a_row_can_be_a_count() -> None:
    first = daily([1.0, 2.0]).expand_dims(station=[57, 58], axis=1)
    first = first.assign_coords(code=("station", ["HUE", "HNI"]))
    second = first.isel(station=[1, 0]).assign_coords(station=[57, 58])
    with pytest.raises(ValueError, match="different 'code'"):
        align_exact(first, second)
    align_exact(first, first.drop_vars("code"))


def test_chosen_stations_must_be_the_same() -> None:
    table = daily([1.0, 2.0]).expand_dims(station=["A", "B"], axis=1)
    align_exact(table.sel(station="A"), table.sel(station="A"))
    with pytest.raises(ValueError, match="different 'station'"):
        align_exact(table.sel(station="A"), table.sel(station="B"))


@pytest.mark.parametrize("labels", [None, [0, 1], [1, 2], [57, 58]])
def test_one_shared_coordinate_does_not_tell_cells_apart(labels: list[int] | None) -> None:
    first = _create_curvilinear("lat", [10.0, 20.0]).assign_coords(lon=("x", [105.0, 105.0]))
    second = first.rename(lat="nav_lat").isel(x=[1, 0])
    if labels is not None:  # labels that only number the cells
        first, second = first.assign_coords(x=labels), second.assign_coords(x=labels)
    with pytest.raises(ValueError, match="cells by lat, lon and lon, nav_lat; "):
        align_exact(first, second)
    with pytest.raises(ValueError, match="different 'nav_lat'"):
        align_exact(first.rename(lat="nav_lat"), second)
    align_exact(first, second.drop_vars("nav_lat"))


def test_position_of_the_whole_array_does_not_tell_cells_apart() -> None:
    first = _create_curvilinear("distance", [10.0, 20.0]).assign_coords(lat=16.0, lon=107.0)
    with pytest.raises(ValueError, match="different 'distance'"):
        align_exact(first, first.isel(x=[1, 0]))
    with pytest.raises(ValueError, match="cells by distance and depth; "):
        align_exact(first, first.isel(x=[1, 0]).rename(distance="depth"))
    with pytest.raises(ValueError, match="different 'lat'"):
        align_exact(first, first.assign_coords(lat=17.0))


def test_lat_and_lon_locate_only_their_own_dimensions() -> None:
    cells = _create_curvilinear("lat", [16.0, 17.0]).assign_coords(lon=("x", [107.0, 108.0]))
    first = cells.expand_dims(level=2, axis=2).assign_coords(height=("level", [2.0, 10.0]))
    with pytest.raises(ValueError, match="different 'height'"):
        align_exact(first, first.isel(level=[1, 0]))
    with pytest.raises(ValueError, match="cells by height and depth; "):
        align_exact(first, first.rename(height="depth"))


def test_labels_in_one_array_only_are_an_error() -> None:
    named = daily([1.0, 2.0]).expand_dims(station=["A", "B"], axis=1)
    unnamed = named.drop_vars("station")
    with pytest.raises(ValueError, match="Only one input has labels on station; "):
        align_exact(named, unnamed)
    with pytest.raises(ValueError, match="Only one input has labels on station; "):
        align_exact(unnamed, named)
    align_exact(unnamed, unnamed)


def test_stacked_grids_of_other_number_types_can_be_equal() -> None:
    # NumPy sorts equal values of 16-bit integers in another order than decimals.
    lon = np.arange(102, 110)
    grid = daily([1.0, 2.0]).expand_dims(lat=[16, 17], lon=lon.astype("int16"), axis=(1, 2))
    decimals = grid.assign_coords(lon=lon.astype(float))
    align_exact(*(da.stack(cell=("lat", "lon")) for da in (grid, decimals)))


def test_axes_that_are_more_than_a_count_are_labels() -> None:
    first = _create_curvilinear("elev", [5.0, 6.0])
    degrees = first.rename(x="lat").assign_coords(lat=[0.0, 1.0])
    for grid in (degrees, first.assign_coords(x=[0.5, 1.5])):
        align_exact(grid, grid.rename(elev="area"))


def test_names_with_empty_cells_are_compared() -> None:
    names = pd.array(["Huế", pd.NA], dtype="string")
    first = _create_curvilinear("lat", [16.0, 21.0]).drop_vars("lat")
    first = first.assign_coords(label=("x", names))
    align_exact(first, first.copy())
    with pytest.raises(ValueError, match="different 'label'"):
        align_exact(first, first.assign_coords(label=("x", names[::-1])))


@pytest.mark.parametrize("name", ["lat", "lon"])
def test_align_exact_tolerates_only_rounding(name: str) -> None:
    first = _create_curvilinear(name, [0, 108.3, 359.9])
    single = np.array([5e-6, 108.3, 359.9], dtype="float32")
    first, second = align_exact(first, _create_curvilinear(name, single.tolist()))
    xr.testing.assert_identical(first[name], second[name])
    with pytest.raises(ValueError, match=f"different '{name}'"):
        align_exact(first, _create_curvilinear(name, [0, 108.3005, 359.9]))


def test_stacked_grid_is_compared_by_its_index() -> None:
    grid = daily([1.0, 2.0]).expand_dims(lat=[16.0, 17.0], lon=[107.0, 108.0], axis=(1, 2))
    cells = grid.stack(cell=("lat", "lon"))
    xr.testing.assert_identical(*align_exact(cells, cells.copy()))
    with pytest.raises(ValueError, match="'lat'"):
        align_exact(cells, cells.isel(cell=[2, 3, 0, 1]))
    rounded = grid.assign_coords(lon=[107.00001, 108.0]).stack(cell=("lat", "lon"))
    with pytest.raises(ValueError, match="cannot align .*'lon'"):
        align_exact(cells, rounded)
    # The pairs of numbers are the same, but each level holds the other coordinate.
    square = grid.assign_coords(lat=[10.0, 11.0], lon=[10.0, 11.0])
    with pytest.raises(ValueError, match="different 'lat'"):
        align_exact(square.stack(cell=("lat", "lon")), square.stack(cell=("lon", "lat")))


def test_cells_that_are_equal_in_32_bits_have_no_order() -> None:
    first = _create_curvilinear("lat", [16.00000004, 16.0])
    align_exact(first, first.assign_coords(lat=first.lat.astype("float32")))


def test_another_order_of_an_axis_is_not_rounding() -> None:
    first = daily([1.0, 2.0]).expand_dims(lat=[16.0, 16.00005], axis=1)
    with pytest.raises(ValueError, match="different 'lat'"):
        align_exact(first, first.isel(lat=[1, 0]))


@pytest.mark.parametrize("name", ["lat", "lon", "latitude", "longitude"])
def test_grid_axes_in_32_and_64_bits_are_the_same(name: str) -> None:
    first = daily([1.0, 2.0]).expand_dims({name: [8.55, 108.3]}, axis=1)
    single = first.assign_coords({name: first[name].astype("float32")})
    xr.testing.assert_identical(*align_exact(first, single))
    with pytest.raises(ValueError, match=f"different '{name}'"):
        align_exact(first, first.assign_coords({name: [8.55, 108.3005]}))
    # Other axes, such as metres or radians, must be equal.
    other = first.rename({name: "x"})
    with pytest.raises(xr.AlignmentError, match="'x'"):
        align_exact(other, other.assign_coords(x=other.x + 5e-5))


@pytest.mark.parametrize("time", [None, [0, 1], []])
def test_filling_days_needs_dates(time: list[int] | None) -> None:
    da = daily([1.0, 2.0]).drop_vars("time")
    if time is not None:
        da = da.isel(time=slice(len(time))).assign_coords(time=time)
    with pytest.raises(ValueError, match="no dates on the time axis"):
        standardize_daily_time(da)
