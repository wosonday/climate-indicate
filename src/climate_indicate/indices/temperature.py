"""Temperature extreme indices."""

from typing import Literal, get_args

import numpy as np
import pandas as pd
import xarray as xr
from xclim.core.calendar import percentile_doy

from climate_indicate.indices.common import (
    build_yearly_result,
    check_threshold,
    count_run_length,
    find_long_runs,
    gather_time,
)
from climate_indicate.quality import (
    TEMPERATURE_MARGIN,
    align_exact,
    check_daily_axis,
    check_reference_coverage,
    check_units,
    check_variable,
    count_missing_days,
    get_year_start_freq,
    validate_temperature_values,
)

ExtremeName = Literal["txx", "txn", "tnx", "tnn"]
PercentileName = Literal["tx90p", "tx10p", "tn90p", "tn10p"]
MIN_SPELL_DAYS = 6  # ETCCDI warm and cold spells
_PERCENTILE_MARGIN = 1e-6
_MIN_THRESHOLD_COVERAGE = 0.8


def _get_variable(name: str, known: tuple[str, ...]) -> str:
    """Return the variable an index needs, from the start of its name."""
    if name not in known:
        raise ValueError(f"name must be one of {', '.join(known)}, got {name!r}")
    return "tasmax" if name.startswith("tx") else "tasmin"


def _prepare_temperature(da: xr.DataArray, variable: str) -> xr.DataArray:
    check_daily_axis(da)
    check_units(da, "degC")
    check_variable(da, variable)
    if da.dtype.kind != "f":
        da = da.astype(float)
    return validate_temperature_values(da)


def calculate_temperature_extreme(
    da: xr.DataArray,
    year_start_month: int = 1,
    *,
    name: ExtremeName,
) -> xr.Dataset:
    """Compute the yearly highest or lowest value of tasmax or tasmin.

    txx and txn take tasmax, tnx and tnn take tasmin; the last letter means max or min.
    """
    da = _prepare_temperature(da, _get_variable(name, get_args(ExtremeName)))
    freq = get_year_start_freq(year_start_month)
    years = da.resample(time=freq)
    extreme = years.max() if name in ("txx", "tnx") else years.min()
    return build_yearly_result({name: (extreme, "degC")}, count_missing_days(da, freq))


def calculate_dtr(
    tasmin: xr.DataArray, tasmax: xr.DataArray, year_start_month: int = 1
) -> xr.Dataset:
    """Compute annual mean diurnal temperature range and missing day count."""
    tasmin = _prepare_temperature(tasmin, "tasmin")
    tasmax = _prepare_temperature(tasmax, "tasmax")
    freq = get_year_start_freq(year_start_month)
    tasmin, tasmax = align_exact(tasmin, tasmax)
    daily_range = tasmax - tasmin
    valid_range = daily_range.where(daily_range >= -TEMPERATURE_MARGIN).clip(min=0)
    missing = count_missing_days(valid_range, freq)
    dtr = valid_range.resample(time=freq).mean()
    return build_yearly_result({"dtr": (dtr, "degC")}, missing)


def calculate_hot_days(
    tasmax: xr.DataArray, threshold: float = 35.0, year_start_month: int = 1
) -> xr.Dataset:
    """Compute annual count of days with tasmax at or above threshold."""
    check_threshold(threshold)
    tasmax = _prepare_temperature(tasmax, "tasmax")
    freq = get_year_start_freq(year_start_month)
    days = (tasmax >= threshold - TEMPERATURE_MARGIN).resample(time=freq).sum()
    return build_yearly_result(
        {"hot_days": (days, "d")}, count_missing_days(tasmax, freq)
    )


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


def _find_exceeding_days(
    da: xr.DataArray,
    reference_period: tuple[int, int],
    percentile: int,
    *,
    above: bool,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Mark days beyond the calendar-day percentile and days without a threshold."""
    check_reference_coverage(da, reference_period)
    da = gather_time(da)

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
    return exceeds, daily_threshold.isnull()


def calculate_percentile_days(
    da: xr.DataArray,
    reference_period: tuple[int, int],
    year_start_month: int = 1,
    *,
    name: PercentileName,
) -> xr.Dataset:
    """Compute the yearly percentage of days beyond a reference percentile.

    tx indices take tasmax, tn indices take tasmin. 90p counts days above the 90th
    percentile of the calendar day, 10p counts days below the 10th.
    """
    da = _prepare_temperature(da, _get_variable(name, get_args(PercentileName)))
    freq = get_year_start_freq(year_start_month)
    is_warm = name.endswith("90p")
    exceeds, lacks_threshold = _find_exceeding_days(
        da, reference_period, 90 if is_warm else 10, above=is_warm
    )
    valid_days = da.resample(time=freq).count()
    percentage = (
        100.0 * exceeds.resample(time=freq).sum() / valid_days.where(valid_days > 0)
    ).where(~lacks_threshold.resample(time=freq).any())
    return build_yearly_result({name: (percentage, "%")}, count_missing_days(da, freq))


def _calculate_spell_days(
    da: xr.DataArray,
    reference_period: tuple[int, int],
    year_start_month: int,
    *,
    is_warm: bool,
) -> xr.Dataset:
    da = _prepare_temperature(da, "tasmax" if is_warm else "tasmin")
    freq = get_year_start_freq(year_start_month)
    exceeds, lacks_threshold = _find_exceeding_days(
        da, reference_period, 90 if is_warm else 10, above=is_warm
    )
    days = find_long_runs(exceeds, MIN_SPELL_DAYS).resample(time=freq).sum()
    days = days.where(~lacks_threshold.resample(time=freq).any())
    name = "wsdi" if is_warm else "csdi"
    return build_yearly_result({name: (days, "d")}, count_missing_days(da, freq))


def calculate_wsdi(
    tasmax: xr.DataArray,
    reference_period: tuple[int, int],
    year_start_month: int = 1,
) -> xr.Dataset:
    """Count days in spells of 6 or more days above the 90th reference percentile.

    A spell across the start of the year gives each year its own days.
    """
    return _calculate_spell_days(
        tasmax, reference_period, year_start_month, is_warm=True
    )


def calculate_csdi(
    tasmin: xr.DataArray,
    reference_period: tuple[int, int],
    year_start_month: int = 1,
) -> xr.Dataset:
    """Count days in spells of 6 or more days below the 10th reference percentile."""
    return _calculate_spell_days(
        tasmin, reference_period, year_start_month, is_warm=False
    )


def calculate_hot_spell(
    tasmax: xr.DataArray, threshold: float = 35.0, year_start_month: int = 1
) -> xr.Dataset:
    """Compute the longest run of days with tasmax at or above threshold.

    A run keeps its length across the start of the year; a missing day ends it.
    """
    check_threshold(threshold)
    tasmax = _prepare_temperature(tasmax, "tasmax")
    freq = get_year_start_freq(year_start_month)
    is_hot = tasmax >= threshold - TEMPERATURE_MARGIN
    longest = count_run_length(is_hot).resample(time=freq).max()
    return build_yearly_result(
        {"hot_spell": (longest, "d")}, count_missing_days(tasmax, freq)
    )


def calculate_cold_days(
    tas: xr.DataArray, threshold: float = 15.0, year_start_month: int = 1
) -> xr.Dataset:
    """Count days with daily mean temperature at or below threshold, and their longest run."""
    check_threshold(threshold)
    tas = _prepare_temperature(tas, "tas")
    freq = get_year_start_freq(year_start_month)
    is_cold = tas <= threshold + TEMPERATURE_MARGIN
    return build_yearly_result(
        {
            "cold_days": (is_cold.resample(time=freq).sum(), "d"),
            "cold_spell": (count_run_length(is_cold).resample(time=freq).max(), "d"),
        },
        count_missing_days(tas, freq),
    )


def calculate_tropical_nights(
    tasmin: xr.DataArray, threshold: float = 20.0, year_start_month: int = 1
) -> xr.Dataset:
    """Count nights with tasmin above threshold (ETCCDI TR uses 20 degC)."""
    check_threshold(threshold)
    tasmin = _prepare_temperature(tasmin, "tasmin")
    freq = get_year_start_freq(year_start_month)
    nights = (tasmin > threshold + TEMPERATURE_MARGIN).resample(time=freq).sum()
    return build_yearly_result(
        {"tropical_nights": (nights, "d")}, count_missing_days(tasmin, freq)
    )
