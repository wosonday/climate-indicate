"""Tests for monthly rainfall and the standardized precipitation index."""

import numpy as np
import pytest
import xarray as xr
from climate_indices import compute
from climate_indices.drought import indices as climate_indices

from climflow.indices.drought import calculate_monthly_total, calculate_spi

REFERENCE = (1981, 2010)


def create_rainfall(calendar: str) -> xr.DataArray:
    time = xr.date_range("1981-01-01", "2060-12-31", freq="D", calendar=calendar)
    rain = np.random.default_rng(1234).gamma(2, 3, size=len(time))
    return xr.DataArray(
        rain, coords={"time": time}, dims="time", name="pr", attrs={"units": "mm d-1"}
    )


@pytest.fixture(scope="module")
def pr() -> xr.DataArray:
    return create_rainfall("standard")


def test_matches_library(pr: xr.DataArray) -> None:
    actual = calculate_spi(pr, [1, 3], REFERENCE)
    totals = pr.resample(time="MS").sum()
    for scale in (1, 3):
        assert actual[f"spi_{scale}"].attrs["units"] == "1"
        assert actual[f"spi_{scale}_valid_fraction"].attrs["units"] == "1"
        expected = climate_indices.spi(
            totals.values,
            scale,
            climate_indices.Distribution.gamma,
            1981,
            *REFERENCE,
            compute.Periodicity.monthly,
        )
        np.testing.assert_allclose(actual[f"spi_{scale}"], expected, rtol=0, atol=1e-9)


def test_reference_is_not_refitted(pr: xr.DataArray) -> None:
    wetter = pr.where(pr.time.dt.year < 2021, pr * 1.3)
    original = calculate_spi(pr, [3], REFERENCE).spi_3
    changed = calculate_spi(wetter, [3], REFERENCE).spi_3
    baseline = slice("1981", "2010")
    future = slice("2021", "2060")
    xr.testing.assert_equal(changed.sel(time=baseline), original.sel(time=baseline))
    assert changed.sel(time=future).mean() > original.sel(time=future).mean()


def test_reference_outside_data_raises(pr: xr.DataArray) -> None:
    with pytest.raises(ValueError, match="1961"):
        calculate_spi(pr, [1], (1961, 1990))


def test_partly_covered_reference_raises(pr: xr.DataArray) -> None:
    with pytest.raises(ValueError, match="1981"):
        calculate_spi(pr.sel(time=slice("1981-03", None)), [1], REFERENCE)


def test_always_dry_month_is_nan(pr: xr.DataArray) -> None:
    dry = pr.where(pr.time.dt.month != 1, 0)
    spi = calculate_spi(dry, [1], REFERENCE).spi_1
    january = spi.time.dt.month == 1
    assert spi.isel(time=january).isnull().all()
    assert np.isfinite(spi.isel(time=~january)).all()


def test_one_missing_reference_month_still_works(pr: xr.DataArray) -> None:
    missing = pr.copy()
    missing.loc[{"time": "1990-01-15"}] = np.nan
    result = calculate_spi(missing, [1, 3], REFERENCE)
    totals = calculate_monthly_total(missing)
    assert totals.attrs["units"] == "mm"
    assert totals.sel(time="1990-01-01").isnull()
    assert result.spi_1_valid_fraction.sel(time="1990-03-01") == 1.0
    assert float(result.spi_3_valid_fraction.sel(time="1990-03-01")) == pytest.approx(
        89 / 90
    )
    assert result.spi_3_valid_fraction.isel(time=slice(2)).isnull().all()
    for scale in (1, 3):
        full = result[f"spi_{scale}"].isel(time=slice(scale - 1, None))
        gap = (full.time.dt.year == 1990) & (full.time.dt.month <= scale)
        assert full.isel(time=gap).isnull().all()
        assert np.isfinite(full.isel(time=~gap)).all()


def test_sparse_reference_is_nan(pr: xr.DataArray) -> None:
    missing = (pr.time.dt.month == 7) & (pr.time.dt.year <= 1987)
    spi = calculate_spi(pr.where(~missing), [1], REFERENCE).spi_1
    july = spi.time.dt.month == 7
    assert spi.isel(time=july).isnull().all()
    assert np.isfinite(spi.isel(time=~july)).all()


def test_record_starting_in_march(pr: xr.DataArray) -> None:
    march = pr.sel(time=slice("1981-03", None))
    result = calculate_spi(march, [1, 3], (1982, 2011))
    xr.testing.assert_equal(result.time, march.resample(time="MS").sum().time)
    assert np.isfinite(result.spi_1).all()
    assert result.spi_3.isel(time=slice(2)).isnull().all()
    assert np.isfinite(result.spi_3.isel(time=slice(2, None))).all()


def test_360_day_monthly_total() -> None:
    time = xr.date_range("1981-01-01", periods=360, freq="D", calendar="360_day")
    pr = xr.DataArray(
        np.ones(360),
        coords={"time": time},
        dims="time",
        name="pr",
        attrs={"units": "mm d-1"},
    )
    totals = calculate_monthly_total(pr)
    assert totals.time.dt.calendar == "360_day"
    np.testing.assert_array_equal(totals, np.full(12, 30.0))


def test_noleap_calendar() -> None:
    pr = create_rainfall("noleap")
    result = calculate_spi(pr, [1, 3], REFERENCE)
    assert result.time.dt.calendar == "noleap"
    assert np.isfinite(result.spi_1).all()
    assert np.isfinite(result.spi_3.isel(time=slice(2, None))).all()


def test_station_equals_single_series(pr: xr.DataArray) -> None:
    stations = xr.concat([pr, pr.roll(time=90)], dim="station")
    result = calculate_spi(stations, [1, 3], REFERENCE)
    for index in range(2):
        single = calculate_spi(stations.isel(station=index), [1, 3], REFERENCE)
        xr.testing.assert_allclose(result.isel(station=index), single)


def test_dask_equals_memory(pr: xr.DataArray) -> None:
    lazy = calculate_spi(pr.chunk({"time": 3650}), [1, 3], REFERENCE)
    assert lazy.spi_3.chunks is not None
    xr.testing.assert_allclose(lazy.compute(), calculate_spi(pr, [1, 3], REFERENCE))
