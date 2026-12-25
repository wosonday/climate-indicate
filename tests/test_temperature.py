"""Tests for temperature extreme indices."""

from functools import partial

import numpy as np
import pytest
import xarray as xr
from dask.callbacks import Callback
from xclim import compute as xclim_compute
from xclim.core.calendar import percentile_doy
from xclim.core.units import convert_units_to
from xclim.indicators import atmos

from climate_indicate.indices.common import MAX_MISSING_DAYS_PER_YEAR
from climate_indicate.indices.temperature import (
    calculate_dtr,
    calculate_hot_days,
    calculate_percentile_days,
    calculate_temperature_extreme,
)

calculate_txx = partial(calculate_temperature_extreme, name="txx")
calculate_tnn = partial(calculate_temperature_extreme, name="tnn")
calculate_tx90p = partial(calculate_percentile_days, name="tx90p")
calculate_tn10p = partial(calculate_percentile_days, name="tn10p")

REFERENCE = (1981, 2010)


def _daily_series(
    values: np.ndarray, *, name: str = "tasmax", units: str = "degC"
) -> xr.DataArray:
    time = xr.date_range("2001-01-01", periods=len(values), freq="D")
    return xr.DataArray(
        np.asarray(values, dtype=float),
        dims="time",
        coords={"time": time},
        attrs={"units": units},
        name=name,
    )


def _random_pair(
    start: str,
    end: str,
    *,
    seed: int = 42,
    calendar: str = "standard",
    standard_name: str | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    time = xr.date_range(
        start,
        end,
        freq="D",
        calendar=calendar,
        use_cftime=calendar != "standard",
    )
    rng = np.random.default_rng(seed)
    tmin_values = rng.uniform(8.0, 24.0, size=len(time))
    tmax_values = tmin_values + rng.uniform(5.0, 15.0, size=len(time))
    attrs = {"units": "degC"}
    if standard_name is not None:
        attrs["standard_name"] = standard_name
    tasmin = xr.DataArray(
        tmin_values, dims="time", coords={"time": time}, attrs=dict(attrs), name="tasmin"
    )
    tasmax = xr.DataArray(
        tmax_values, dims="time", coords={"time": time}, attrs=dict(attrs), name="tasmax"
    )
    return tasmin, tasmax


def _extract_single_var(result: xr.Dataset | xr.DataArray) -> xr.DataArray:
    if isinstance(result, xr.Dataset):
        assert len(result.data_vars) == 1
        return next(iter(result.data_vars.values()))
    return result


def test_hand_calculated_year_and_exact_threshold() -> None:
    tmax_vals = np.full(365, 30.0)
    tmax_vals[10] = 35.0
    tmax_vals[20] = 38.0
    tmax_vals[30] = 40.5

    tmin_vals = np.full(365, 20.0)
    tmin_vals[5] = 12.5
    tmin_vals[10] = 25.0
    tmin_vals[20] = 28.0
    tmin_vals[30] = 30.5

    tasmax = _daily_series(tmax_vals, name="tasmax")
    tasmin = _daily_series(tmin_vals, name="tasmin")

    txx = calculate_txx(tasmax)
    assert txx["txx"].values == pytest.approx([40.5])
    assert txx["txx"].attrs["units"] == "degC"
    assert txx["txx_missing_days"].values == pytest.approx([0.0])
    assert txx["txx_missing_days"].attrs["units"] == "d"

    tnn = calculate_tnn(tasmin)
    assert tnn["tnn"].values == pytest.approx([12.5])
    assert tnn["tnn"].attrs["units"] == "degC"
    assert tnn["tnn_missing_days"].values == pytest.approx([0.0])
    assert tnn["tnn_missing_days"].attrs["units"] == "d"

    dtr = calculate_dtr(tasmin, tasmax)
    assert dtr["dtr"].values == pytest.approx([(364 * 10.0 + 17.5) / 365])
    assert dtr["dtr"].attrs["units"] == "degC"
    assert dtr["dtr_missing_days"].values == pytest.approx([0.0])
    assert dtr["dtr_missing_days"].attrs["units"] == "d"

    hot = calculate_hot_days(tasmax)
    assert hot["hot_days"].values == pytest.approx([3.0])
    assert hot["hot_days"].attrs["units"] == "d"
    assert hot["hot_days_missing_days"].values == pytest.approx([0.0])
    assert hot["hot_days_missing_days"].attrs["units"] == "d"


def test_missing_days_threshold_and_partial_last_year() -> None:
    assert MAX_MISSING_DAYS_PER_YEAR == 15
    tasmin, tasmax = _random_pair("2001-01-01", "2004-01-10", seed=7)
    tasmax = tasmax.copy()
    tasmin = tasmin.copy()
    # 2001: 15 missing days (kept); 2002: 16 missing days (NaN); 2003: 0; 2004: partial (10 days)
    tasmax[:15] = np.nan
    tasmin[:15] = np.nan
    tasmax[365 : 365 + 16] = np.nan
    tasmin[365 : 365 + 16] = np.nan

    for ds, name in (
        (calculate_txx(tasmax), "txx"),
        (calculate_tnn(tasmin), "tnn"),
        (calculate_dtr(tasmin, tasmax), "dtr"),
        (calculate_hot_days(tasmax), "hot_days"),
    ):
        values = ds[name].values
        missing = ds[f"{name}_missing_days"].values
        assert np.isfinite(values[0])
        assert np.isnan(values[1])
        assert np.isfinite(values[2])
        assert np.isnan(values[3])
        assert missing == pytest.approx([15.0, 16.0, 0.0, 356.0])


def test_dtr_excludes_inverted_day_and_counts_as_missing() -> None:
    tmin_vals = np.full(365, 20.0)
    tmax_vals = np.full(365, 30.0)
    tmin_vals[50] = 25.0
    tmax_vals[50] = 20.0
    tasmin = _daily_series(tmin_vals, name="tasmin")
    tasmax = _daily_series(tmax_vals, name="tasmax")

    out = calculate_dtr(tasmin, tasmax)
    assert out["dtr"].values == pytest.approx([10.0])
    assert out["dtr_missing_days"].values == pytest.approx([1.0])

    # 15 NaN days plus 1 inverted day exceeds the 15-day missing threshold.
    tasmax[:15] = np.nan
    out_too_many = calculate_dtr(tasmin, tasmax)
    assert np.isnan(out_too_many["dtr"].values[0])
    assert out_too_many["dtr_missing_days"].values == pytest.approx([16.0])


def test_dtr_mismatched_time_or_grid_raises() -> None:
    tasmin, tasmax = _random_pair("2001-01-01", "2001-12-31", seed=11)

    with pytest.raises(ValueError, match="align"):
        calculate_dtr(tasmin, tasmax.isel(time=slice(1, None)))

    grid_min = xr.concat([tasmin, tasmin], dim="station").assign_coords(
        station=["A", "B"]
    )
    grid_max = xr.concat([tasmax, tasmax], dim="station").assign_coords(
        station=["A", "C"]
    )
    with pytest.raises(ValueError, match="'station'"):
        calculate_dtr(grid_min, grid_max)

    other_dim = grid_max.rename({"station": "lat"})
    with pytest.raises(ValueError, match="dimensions"):
        calculate_dtr(grid_min, other_dim)


def test_invalid_units_and_missing_code_raise() -> None:
    tasmin, tasmax = _random_pair("2001-01-01", "2002-12-31", seed=13)

    kelvin_max = tasmax.assign_attrs(units="K")
    kelvin_min = tasmin.assign_attrs(units="K")
    with pytest.raises(ValueError, match="degC"):
        calculate_txx(kelvin_max)
    with pytest.raises(ValueError, match="degC"):
        calculate_tnn(kelvin_min)
    with pytest.raises(ValueError, match="degC"):
        calculate_dtr(kelvin_min, tasmax)
    with pytest.raises(ValueError, match="degC"):
        calculate_hot_days(kelvin_max)
    with pytest.raises(ValueError, match="degC"):
        calculate_tx90p(kelvin_max, (2001, 2002))
    with pytest.raises(ValueError, match="degC"):
        calculate_tn10p(kelvin_min, (2001, 2002))

    bad_max = tasmax.copy()
    bad_max[10] = -99.0
    bad_min = tasmin.copy()
    bad_min[10] = -99.0
    with pytest.raises(ValueError, match="temperature"):
        calculate_txx(bad_max)
    with pytest.raises(ValueError, match="temperature"):
        calculate_tnn(bad_min)
    with pytest.raises(ValueError, match="temperature"):
        calculate_dtr(bad_min, tasmax)
    with pytest.raises(ValueError, match="temperature"):
        calculate_hot_days(bad_max)
    with pytest.raises(ValueError, match="temperature"):
        calculate_tx90p(bad_max, (2001, 2002))
    with pytest.raises(ValueError, match="temperature"):
        calculate_tn10p(bad_min, (2001, 2002))

    with pytest.raises(ValueError, match="year_start_month"):
        calculate_txx(tasmax, year_start_month=0)
    with pytest.raises(ValueError, match="year_start_month"):
        calculate_tx90p(tasmax, (2001, 2002), year_start_month=13)
    with pytest.raises(ValueError, match="1981"):
        calculate_tx90p(tasmax, REFERENCE)
    with pytest.raises(ValueError, match="1981"):
        calculate_tn10p(tasmin, REFERENCE)


def _extract_celsius(dataset: xr.Dataset) -> xr.DataArray:
    return convert_units_to(_extract_single_var(dataset), "degC")


def test_matches_xclim_atmos_indicators() -> None:
    tasmin, tasmax = _random_pair(
        "2001-01-01",
        "2005-12-31",
        seed=21,
        standard_name="air_temperature",
    )

    xr.testing.assert_allclose(
        calculate_txx(tasmax)["txx"],
        _extract_celsius(atmos.tx_max(tasmax=tasmax, freq="YS")),
    )
    xr.testing.assert_allclose(
        calculate_tnn(tasmin)["tnn"],
        _extract_celsius(atmos.tn_min(tasmin=tasmin, freq="YS")),
    )
    xr.testing.assert_allclose(
        calculate_dtr(tasmin, tasmax)["dtr"],
        _extract_single_var(
            atmos.daily_temperature_range(tasmin=tasmin, tasmax=tasmax, freq="YS")
        ),
    )
    xr.testing.assert_allclose(
        calculate_hot_days(tasmax, threshold=35.0)["hot_days"],
        _extract_single_var(
            atmos.tx_days_above(
                tasmax=tasmax, thresh="35 degC", condition=">=", freq="YS"
            )
        ),
    )


@pytest.mark.parametrize(
    ("calendar", "end"),
    [
        ("standard", "2015-12-31"),
        ("noleap", "2015-12-31"),
        ("360_day", "2015-12-30"),
    ],
)
def test_percentile_day_counts_match_xclim_compute(calendar: str, end: str) -> None:
    tasmin, tasmax = _random_pair(
        "1981-01-01",
        end,
        seed=31,
        calendar=calendar,
    )

    tx90p = calculate_tx90p(tasmax, REFERENCE)
    tn10p = calculate_tn10p(tasmin, REFERENCE)
    assert tx90p["tx90p"].attrs["units"] == "%"
    assert tx90p["tx90p_missing_days"].attrs["units"] == "d"
    assert tn10p["tn10p"].attrs["units"] == "%"
    assert tn10p["tn10p_missing_days"].attrs["units"] == "d"
    assert tx90p.time.dt.calendar == tasmax.time.dt.calendar
    assert tn10p.time.dt.calendar == tasmin.time.dt.calendar

    days_per_year = tasmax.resample(time="YS-JAN").count()
    ref_max = tasmax.sel(time=slice("1981", "2010"))
    ref_min = tasmin.sel(time=slice("1981", "2010"))
    per90 = percentile_doy(ref_max, window=5, per=90).squeeze("percentiles", drop=True)
    per10 = percentile_doy(ref_min, window=5, per=10).squeeze("percentiles", drop=True)

    xr.testing.assert_allclose(
        tx90p["tx90p"] * days_per_year / 100.0,
        xclim_compute.tx90p(tasmax, per90, freq="YS"),
    )
    xr.testing.assert_allclose(
        tn10p["tn10p"] * days_per_year / 100.0,
        xclim_compute.tn10p(tasmin, per10, freq="YS"),
    )


def test_constant_series_and_post_reference_warming() -> None:
    time = xr.date_range("1981-01-01", "2015-12-31", freq="D")
    constant = xr.DataArray(
        np.full(len(time), 25.0),
        dims="time",
        coords={"time": time},
        attrs={"units": "degC"},
        name="tasmax",
    )
    assert (calculate_tx90p(constant, REFERENCE)["tx90p"].values == 0.0).all()
    constant = constant.rename("tasmin")
    assert (calculate_tn10p(constant, REFERENCE)["tn10p"].values == 0.0).all()

    tasmin, tasmax = _random_pair("1981-01-01", "2015-12-31", seed=41)
    warmer_max = tasmax.where(tasmax.time.dt.year <= 2010, tasmax + 2.0)
    base_tx90p = calculate_tx90p(tasmax, REFERENCE)["tx90p"]
    warm_tx90p = calculate_tx90p(warmer_max, REFERENCE)["tx90p"]
    xr.testing.assert_equal(
        warm_tx90p.sel(time=slice("1981", "2010")),
        base_tx90p.sel(time=slice("1981", "2010")),
    )
    assert (
        warm_tx90p.sel(time=slice("2011", "2015")).mean()
        > base_tx90p.sel(time=slice("2011", "2015")).mean()
    )

    cooler_min = tasmin.where(tasmin.time.dt.year <= 2010, tasmin - 2.0)
    base_tn10p = calculate_tn10p(tasmin, REFERENCE)["tn10p"]
    cool_tn10p = calculate_tn10p(cooler_min, REFERENCE)["tn10p"]
    xr.testing.assert_equal(
        cool_tn10p.sel(time=slice("1981", "2010")),
        base_tn10p.sel(time=slice("1981", "2010")),
    )
    assert (
        cool_tn10p.sel(time=slice("2011", "2015")).mean()
        > base_tn10p.sel(time=slice("2011", "2015")).mean()
    )


def test_reference_threshold_validity_80_percent_cutoff() -> None:
    tasmin, tasmax = _random_pair("1981-01-01", "2012-12-31", seed=51)
    window_days = tasmax.time.dt.dayofyear.isin([98, 99, 100, 101, 102])

    # 7 of 30 reference years missing -> 23/30 < 0.8 -> NaN threshold -> all years NaN
    too_sparse = window_days & (tasmax.time.dt.year <= 1987)
    assert calculate_tx90p(tasmax.where(~too_sparse), REFERENCE)["tx90p"].isnull().all()
    assert calculate_tn10p(tasmin.where(~too_sparse), REFERENCE)["tn10p"].isnull().all()

    # 6 of 30 reference years missing -> 24/30 == 0.8 -> valid threshold -> all years finite
    at_cutoff = window_days & (tasmax.time.dt.year <= 1986)
    assert np.isfinite(
        calculate_tx90p(tasmax.where(~at_cutoff), REFERENCE)["tx90p"]
    ).all()
    assert np.isfinite(
        calculate_tn10p(tasmin.where(~at_cutoff), REFERENCE)["tn10p"]
    ).all()


def test_year_start_month_november() -> None:
    time = xr.date_range("2001-01-01", "2002-12-31", freq="D")
    tasmax = xr.DataArray(
        np.full(len(time), 30.0), dims="time", coords={"time": time}, attrs={"units": "degC"}
    )
    tasmin = xr.DataArray(
        np.full(len(time), 20.0), dims="time", coords={"time": time}, attrs={"units": "degC"}
    )
    tasmax.loc[{"time": "2001-11-15"}] = 42.0
    tasmin.loc[{"time": "2001-11-15"}] = 10.0

    txx = calculate_txx(tasmax, year_start_month=11)
    assert txx.time.dt.strftime("%Y-%m-%d").values.tolist() == [
        "2000-11-01",
        "2001-11-01",
        "2002-11-01",
    ]
    assert np.isnan(txx["txx"].values[0])
    assert txx["txx"].values[1] == pytest.approx(42.0)
    assert np.isnan(txx["txx"].values[2])

    tnn = calculate_tnn(tasmin, year_start_month=11)
    assert np.isnan(tnn["tnn"].values[0])
    assert tnn["tnn"].values[1] == pytest.approx(10.0)
    assert np.isnan(tnn["tnn"].values[2])

    hot = calculate_hot_days(tasmax, year_start_month=11)
    assert np.isnan(hot["hot_days"].values[0])
    assert hot["hot_days"].values[1] == pytest.approx(1.0)
    assert np.isnan(hot["hot_days"].values[2])


def test_dask_equals_memory_and_stays_lazy() -> None:
    tasmin, tasmax = _random_pair("1981-01-01", "2012-12-31", seed=61)
    tmin_grid = xr.concat([tasmin, tasmin.roll(time=30)], dim="station").assign_coords(
        station=["S1", "S2"]
    )
    tmax_grid = xr.concat([tasmax, tasmax.roll(time=30)], dim="station").assign_coords(
        station=["S1", "S2"]
    )
    tmin_dask = tmin_grid.chunk({"time": 3650, "station": 1})
    tmax_dask = tmax_grid.chunk({"time": 3650, "station": 1})

    def reject_compute(_graph: object) -> None:
        pytest.fail("Temperature index construction must stay lazy")

    with Callback(start=reject_compute):
        lazy_results = [
            calculate_txx(tmax_dask),
            calculate_tnn(tmin_dask),
            calculate_dtr(tmin_dask, tmax_dask),
            calculate_hot_days(tmax_dask),
            calculate_tx90p(tmax_dask, REFERENCE),
            calculate_tn10p(tmin_dask, REFERENCE),
        ]

    eager_results = [
        calculate_txx(tmax_grid),
        calculate_tnn(tmin_grid),
        calculate_dtr(tmin_grid, tmax_grid),
        calculate_hot_days(tmax_grid),
        calculate_tx90p(tmax_grid, REFERENCE),
        calculate_tn10p(tmin_grid, REFERENCE),
    ]

    for lazy, eager in zip(lazy_results, eager_results, strict=True):
        for var in lazy.data_vars.values():
            assert var.chunks is not None
        xr.testing.assert_allclose(lazy.compute(), eager)


def test_integer_input_does_not_overflow() -> None:
    tasmin = _daily_series(np.full(365, 20), name="tasmin").astype("uint8")
    tasmax = _daily_series(np.full(365, 30)).astype("uint8")
    tasmax[4] = 15
    result = calculate_dtr(tasmin, tasmax)
    assert result.dtr.item() == 10
    assert result.dtr_missing_days.item() == 1


def test_reference_without_leap_year() -> None:
    values = np.random.default_rng(5).normal(30, 1, 365 * 3 + 366)
    result = calculate_tx90p(_daily_series(values), (2001, 2003))
    assert result.tx90p.notnull().values.tolist() == [True, True, True, False]


def test_percentage_uses_valid_days() -> None:
    values = np.full(365 * 30 + 7 + 365, 20.0)
    values[-365:] = 25
    values[-15:] = np.nan
    tasmax = _daily_series(values)
    result = calculate_tx90p(tasmax, (2001, 2030)).tx90p
    assert result[-1].item() == 100
    tasmax[-16] = np.nan
    assert np.isnan(calculate_tx90p(tasmax, (2001, 2030)).tx90p[-1].item())


@pytest.mark.parametrize(("threshold", "days"), [(29.9, 365), (30.1, 0)])
def test_hot_day_threshold_is_used(threshold: float, days: int) -> None:
    tasmax = _daily_series(np.full(365, 30.0))
    assert calculate_hot_days(tasmax, threshold).hot_days.item() == days


def test_threshold_coverage_pools_edge_windows() -> None:
    time = xr.date_range(
        "1981-01-01", "2010-12-31", freq="D", calendar="noleap", use_cftime=True
    )
    values = np.random.default_rng(8).normal(30, 1, time.size)
    tasmax = xr.DataArray(
        values, dims="time", coords={"time": time}, attrs={"units": "degC"}
    )
    # The 1 January window keeps 118 of 148 values, just under 80%.
    for year in range(1982, 1988):
        tasmax.loc[f"{year - 1}-12-30":f"{year}-01-03"] = np.nan
    assert calculate_tx90p(tasmax, REFERENCE).tx90p.isnull().all()


@pytest.mark.parametrize("value", [20.1, 35.3, 41.7])
def test_constant_float32_series_has_no_exceedance(value: float) -> None:
    tasmax = _daily_series(np.full(365 * 30 + 7, value)).astype("float32")
    assert (calculate_tx90p(tasmax, (2001, 2030)).tx90p == 0).all()
    tasmin = tasmax.rename("tasmin")
    assert (calculate_tn10p(tasmin, (2001, 2030)).tn10p == 0).all()
