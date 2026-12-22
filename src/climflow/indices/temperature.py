"""Temperature extreme indices."""

import numpy as np
import pandas as pd
import xarray as xr
from xclim.core.calendar import percentile_doy

from climflow.quality import (
    YEAR_START_FREQS,
    align_exact,
    check_daily_axis,
    check_reference_coverage,
    check_units,
    count_missing_days,
    validate_temperature_values,
)

MAX_MISSING_DAYS_PER_YEAR = 15
_PERCENTILE_MARGIN = 1e-6
_MIN_THRESHOLD_COVERAGE = 0.8


def _year_start_freq(year_start_month: int) -> str:
    if not 1 <= year_start_month <= 12:
        raise ValueError(
            f"year_start_month must be between 1 and 12, got {year_start_month}"
        )
    return YEAR_START_FREQS[year_start_month - 1]


def _prepare_temperature(da: xr.DataArray) -> xr.DataArray:
    check_daily_axis(da)
    check_units(da, "degC")
    if da.dtype.kind != "f":
        da = da.astype(float)
    return validate_temperature_values(da)


def calculate_txx(tasmax: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute annual maximum of daily maximum temperature and missing day count."""
    tasmax = _prepare_temperature(tasmax)
    freq = _year_start_freq(year_start_month)
    missing = count_missing_days(tasmax, freq)
    txx = (
        tasmax.resample(time=freq)
        .max()
        .where(missing <= MAX_MISSING_DAYS_PER_YEAR)
        .assign_attrs(units="degC")
    )
    return xr.Dataset({"txx": txx, "txx_missing_days": missing})


def calculate_tnn(tasmin: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute annual minimum of daily minimum temperature and missing day count."""
    tasmin = _prepare_temperature(tasmin)
    freq = _year_start_freq(year_start_month)
    missing = count_missing_days(tasmin, freq)
    tnn = (
        tasmin.resample(time=freq)
        .min()
        .where(missing <= MAX_MISSING_DAYS_PER_YEAR)
        .assign_attrs(units="degC")
    )
    return xr.Dataset({"tnn": tnn, "tnn_missing_days": missing})


def calculate_dtr(
    tasmin: xr.DataArray, tasmax: xr.DataArray, year_start_month: int = 1
) -> xr.Dataset:
    """Compute annual mean diurnal temperature range and missing day count."""
    tasmin = _prepare_temperature(tasmin)
    tasmax = _prepare_temperature(tasmax)
    freq = _year_start_freq(year_start_month)
    tasmin, tasmax = align_exact(tasmin, tasmax)
    daily_range = tasmax - tasmin
    valid_range = daily_range.where(daily_range >= 0)
    missing = count_missing_days(valid_range, freq)
    dtr = (
        valid_range.resample(time=freq)
        .mean()
        .where(missing <= MAX_MISSING_DAYS_PER_YEAR)
        .assign_attrs(units="degC")
    )
    return xr.Dataset({"dtr": dtr, "dtr_missing_days": missing})


def calculate_hot_days(
    tasmax: xr.DataArray, threshold: float = 35.0, year_start_month: int = 1
) -> xr.Dataset:
    """Compute annual count of days with tasmax at or above threshold."""
    tasmax = _prepare_temperature(tasmax)
    freq = _year_start_freq(year_start_month)
    missing = count_missing_days(tasmax, freq)
    hot_days = (
        (tasmax >= threshold)
        .resample(time=freq)
        .sum()
        .where(missing <= MAX_MISSING_DAYS_PER_YEAR)
        .assign_attrs(units="d")
    )
    return xr.Dataset({"hot_days": hot_days, "hot_days_missing_days": missing})


def _calculate_block_threshold(
    values: np.ndarray,
    time: pd.DatetimeIndex | xr.CFTimeIndex,
    reference_period: tuple[int, int],
    percentile: int,
) -> np.ndarray:
    """Return each day's percentile threshold for in-memory cells, time last."""
    dims = [f"cell_{axis}" for axis in range(values.ndim - 1)] + ["time"]
    da = xr.DataArray(values.astype(float), dims=dims, coords={"time": time})
    start, end = reference_period
    reference = da.sel(time=slice(f"{start:04d}", f"{end:04d}"))
    threshold = percentile_doy(reference, window=5, per=percentile).squeeze(
        "percentiles", drop=True
    )
    # Pool the counts: windows at the edges of the reference hold fewer days.
    valid = reference.notnull()
    valid_count = valid.rolling(time=5, center=True, min_periods=1).sum().groupby("time.dayofyear").sum()
    size = xr.ones_like(valid, dtype=float).rolling(time=5, center=True, min_periods=1).sum()
    threshold_valid = valid_count / size.groupby("time.dayofyear").sum()
    threshold = threshold.where(threshold_valid >= _MIN_THRESHOLD_COVERAGE)
    # A reference without leap years has no threshold for day 366.
    threshold = threshold.reindex(dayofyear=np.arange(1, 367))
    return threshold.sel(dayofyear=da.time.dt.dayofyear).transpose(*dims).to_numpy()


def _calculate_percentile_exceedance(
    da: xr.DataArray,
    reference_period: tuple[int, int],
    year_start_month: int,
    percentile: int,
    *,
    above: bool,
) -> tuple[xr.DataArray, xr.DataArray]:
    da = _prepare_temperature(da)
    freq = _year_start_freq(year_start_month)
    check_reference_coverage(da, reference_period)
    if da.chunks is not None:
        da = da.chunk({dim: -1 if dim == "time" else "auto" for dim in da.dims})

    daily_threshold = xr.apply_ufunc(
        _calculate_block_threshold,
        da,
        kwargs={
            "time": da.indexes["time"],
            "reference_period": reference_period,
            "percentile": percentile,
        },
        input_core_dims=[["time"]],
        output_core_dims=[["time"]],
        dask="parallelized",
        output_dtypes=[float],
    ).transpose(*da.dims)
    exceeds = (
        da > daily_threshold + _PERCENTILE_MARGIN
        if above
        else da < daily_threshold - _PERCENTILE_MARGIN
    )

    missing = count_missing_days(da, freq)
    valid_days = da.resample(time=freq).count()
    exceeding_days = exceeds.resample(time=freq).sum()
    has_nan_threshold = daily_threshold.isnull().resample(time=freq).any()
    percentage = (
        (100.0 * exceeding_days / valid_days.where(valid_days > 0))
        .where((missing <= MAX_MISSING_DAYS_PER_YEAR) & ~has_nan_threshold)
        .assign_attrs(units="%")
    )
    return percentage, missing


def calculate_tx90p(
    tasmax: xr.DataArray,
    reference_period: tuple[int, int],
    year_start_month: int = 1,
) -> xr.Dataset:
    """Compute annual percentage of warm days above the 90th reference percentile."""
    tx90p, missing = _calculate_percentile_exceedance(
        tasmax, reference_period, year_start_month, 90, above=True
    )
    return xr.Dataset({"tx90p": tx90p, "tx90p_missing_days": missing})


def calculate_tn10p(
    tasmin: xr.DataArray,
    reference_period: tuple[int, int],
    year_start_month: int = 1,
) -> xr.Dataset:
    """Compute annual percentage of cool nights below the 10th reference percentile."""
    tn10p, missing = _calculate_percentile_exceedance(
        tasmin, reference_period, year_start_month, 10, above=False
    )
    return xr.Dataset({"tn10p": tn10p, "tn10p_missing_days": missing})
