"""Tests for monthly rainfall and the standardized precipitation index."""

from math import prod

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from climate_indices import compute
from climate_indices.drought import indices as climate_indices
from dask.callbacks import Callback

from climate_indicate.indices.drought import (
    calculate_monthly_total,
    calculate_spi,
    calculate_sri,
    find_unreliable_months,
)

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


def test_monthly_total_requires_units(pr: xr.DataArray) -> None:
    with pytest.raises(ValueError, match="Expected units 'mm d-1', got None"):
        calculate_monthly_total(pr.drop_attrs())


def test_spi_requires_units_before_reference_check(pr: xr.DataArray) -> None:
    with pytest.raises(ValueError, match="Expected units 'mm d-1', got None"):
        calculate_spi(pr.drop_attrs(), [1], (1961, 1990))


def test_missing_row_raises(pr: xr.DataArray) -> None:
    gap = pr.sel(time=slice("2001", "2002")).drop_sel(time="2001-12-31")
    with pytest.raises(ValueError, match="daily"):
        calculate_monthly_total(gap)
    with pytest.raises(ValueError, match="daily"):
        calculate_spi(gap, [1], (2001, 2002))


def test_matches_library(pr: xr.DataArray) -> None:
    scales = (1, 3, 6, 12)
    actual = calculate_spi(pr, scales, REFERENCE)
    totals = pr.resample(time="MS").sum()
    for scale in scales:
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


@pytest.mark.parametrize(
    ("start", "end"),
    [("1981-01-15", "2010-12-15"), ("1981-01-02", "2010-12-31")],
)
def test_spi_rejects_partial_reference_months(
    pr: xr.DataArray, start: str, end: str
) -> None:
    with pytest.raises(ValueError, match="1981.*2010"):
        calculate_spi(pr.sel(time=slice(start, end)), [1], REFERENCE)


def test_find_unreliable_months() -> None:
    totals = np.random.default_rng(1).gamma(2, 50, (30, 12))
    totals[:6, 0] = np.nan  # 24 of 30 years: kept
    totals[:7, 1] = np.nan  # 23 of 30 years: rejected
    totals[:, 2] = 0  # always dry: rejected
    totals[:, 3] = 0
    totals[:3, 3] = np.nan  # always dry where valid: rejected
    totals[1:, 4] = 0  # one wet year: rejected
    totals[:, 5] = np.nan  # no data: rejected
    unreliable = find_unreliable_months(totals)
    assert np.flatnonzero(unreliable).tolist() == [1, 2, 3, 4, 5]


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


def test_reference_at_80_percent_is_kept(pr: xr.DataArray) -> None:
    missing = (pr.time.dt.month == 7) & (pr.time.dt.year <= 1986)
    spi = calculate_spi(pr.where(~missing), [1], REFERENCE).spi_1
    july = spi.sel(time=spi.time.dt.month == 7)
    assert july.sel(time=slice("1981", "1986")).isnull().all()
    assert np.isfinite(july.sel(time=slice("1987", None))).all()


def test_sparse_reference_is_nan_at_scale_3(pr: xr.DataArray) -> None:
    missing = (pr.time.dt.month == 7) & (pr.time.dt.year <= 1987)
    spi = calculate_spi(pr.where(~missing), [3], REFERENCE).spi_3
    full = spi.isel(time=slice(2, None))
    affected = full.time.dt.month.isin([7, 8, 9])
    assert full.isel(time=affected).isnull().all()
    assert np.isfinite(full.isel(time=~affected)).all()


def test_record_starting_in_march(pr: xr.DataArray) -> None:
    march = pr.sel(time=slice("1981-03", None))
    reference = (1982, 2011)
    result = calculate_spi(march, [1, 3], reference)
    totals = march.resample(time="MS").sum()
    xr.testing.assert_equal(result.time, totals.time)
    assert np.isfinite(result.spi_1).all()
    assert result.spi_3.isel(time=slice(2)).isnull().all()
    assert np.isfinite(result.spi_3.isel(time=slice(2, None))).all()
    padded = np.pad(totals.values, (2, 0), constant_values=np.nan)
    for scale in (1, 3):
        expected = climate_indices.spi(
            padded,
            scale,
            climate_indices.Distribution.gamma,
            1981,
            *reference,
            compute.Periodicity.monthly,
        )
        np.testing.assert_allclose(
            result[f"spi_{scale}"], expected[2:], rtol=0, atol=1e-9
        )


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


@pytest.mark.parametrize("use_dask", [False, True])
def test_grid_with_ocean_cell(pr: xr.DataArray, use_dask: bool) -> None:
    grid = xr.concat([xr.full_like(pr, np.nan), pr], dim="lon").expand_dims(lat=[0])
    if use_dask:
        grid = grid.chunk({"time": 3650, "lon": 1})
    result = calculate_spi(grid, [1, 3], REFERENCE).compute()
    for scale in (1, 3):
        spi = result[f"spi_{scale}"]
        assert spi.isel(lon=0).isnull().all()
        assert np.isfinite(spi.isel(lon=1, time=slice(scale - 1, None))).all()


def test_large_grid_has_bounded_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    time = xr.date_range("1981-01-01", "2060-12-31", freq="D")
    grid = xr.DataArray(
        da.zeros((len(time), 1000, 1000), chunks=(16, 1000, 1000)),
        dims=("time", "lat", "lon"),
        coords={"time": time},
        attrs={"units": "mm d-1"},
    )
    # Supply the known monthly totals and fractions for this all-zero grid.
    # This isolates rechunking from the cost of building 960 resampling graphs.
    def get_monthly_rainfall(pr: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]:
        months = pr.time[pr.time.dt.day == 1]
        totals = xr.DataArray(
            da.zeros((len(months), 1000, 1000), chunks=(12, 1000, 1000)),
            dims=pr.dims,
            coords={"time": months},
            attrs={"units": "mm"},
        )
        return totals, xr.ones_like(totals).assign_attrs(units="1")

    monkeypatch.setattr(
        "climate_indicate.indices.drought._calculate_monthly_sums", get_monthly_rainfall
    )

    def reject_compute(_graph: object) -> None:
        pytest.fail("The grid must stay lazy")

    with Callback(start=reject_compute):
        result = calculate_spi(grid, [1], REFERENCE)
    for name in ("spi_1", "spi_1_valid_fraction"):
        data = result[name]
        assert data.chunks is not None
        assert data.shape == (80 * 12, 1000, 1000)
        largest_block = prod(max(axis) for axis in data.chunks) * data.dtype.itemsize
        assert largest_block <= 256 * 1024**2


def test_dask_equals_memory(pr: xr.DataArray) -> None:
    stations = xr.concat([pr, pr.roll(time=90)], dim="station")
    lazy = calculate_spi(
        stations.chunk({"time": 3650, "station": 1}), [1, 3], REFERENCE
    )
    assert lazy.spi_3.chunks is not None
    assert lazy.spi_3_valid_fraction.chunks is not None
    xr.testing.assert_allclose(
        lazy.compute(), calculate_spi(stations, [1, 3], REFERENCE)
    )


def test_months_dry_in_over_half_of_the_years_are_unreliable() -> None:
    totals = np.random.default_rng(1).gamma(2, 50, (30, 12))
    totals[:15, 0] = 0  # half: a dry month gets an index of 0
    totals[:16, 1] = 0
    totals[:29, 2] = 0
    totals[:14, 3] = 0
    totals[24:, 3] = np.nan  # 14 of 24 valid years
    assert np.flatnonzero(find_unreliable_months(totals)).tolist() == [1, 2, 3]


def test_mostly_dry_month_is_nan_in_every_year() -> None:
    pr = create_rainfall("standard").sel(time=slice("1981", "2020"))
    month, year = pr.time.dt.month, pr.time.dt.year
    pr = pr.where((month != 1) | (year == 1990) | (year > 2010), 0)
    spi = calculate_spi(pr, [1], REFERENCE).spi_1
    is_january = spi.time.dt.month == 1
    assert spi[is_january].isnull().all()
    assert spi[~is_january].notnull().all()


def test_months_that_never_vary_are_unreliable() -> None:
    totals = np.random.default_rng(8).gamma(2, 50, (30, 12))
    totals[:, 0] = 60.2
    totals[:, 1] = 60.2 + 1e-9 * np.arange(30)  # rounding only
    totals[:10, 2], totals[10:, 2] = 0, 60.2  # every wet year is alike
    totals[:, 3], totals[4, 3] = 60.2, 60.1  # one year differs
    totals[:3, 4] = np.nan
    assert np.flatnonzero(find_unreliable_months(totals)).tolist() == [0, 1, 2]


def test_constant_release_has_no_index() -> None:
    # The gamma fit gave -3.09, extreme drought, to a flow of 7.9 after years of 8.0.
    q = create_rainfall("standard").sel(time=slice("1981", "2015")).rename("q")
    month, year = q.time.dt.month, q.time.dt.year
    is_constant = month.isin([1, 3])
    q = q.where(~is_constant, 8.0).where(~is_constant | (year != 2012), 7.9)
    sri = calculate_sri(q.assign_attrs(units="m3 s-1"), [1], REFERENCE).sri_1
    is_undefined = sri.time.dt.month.isin([1, 3])
    assert sri[is_undefined].isnull().all()
    assert sri[~is_undefined].notnull().all()
