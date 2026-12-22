import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climflow.quality import (
    calculate_valid_fraction,
    standardize_daily_time,
    standardize_precipitation,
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


def test_missing_code_raises() -> None:
    with pytest.raises(ValueError, match="negative"):
        standardize_precipitation(daily([1.0, -99.0]))


def test_missing_code_names_the_station() -> None:
    da = daily([-99.0]).expand_dims(station=["ST07"], axis=1)
    with pytest.raises(ValueError, match="ST07"):
        standardize_precipitation(da)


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
