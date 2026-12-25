"""Precipitation extreme indices."""

from collections.abc import Sequence

import xarray as xr

from climate_indicate.indices.common import (
    THRESHOLD_MARGIN,
    build_yearly_result,
    calculate_reference_quantile,
    check_percentage,
    check_threshold,
    count_run_length,
    set_units,
    sum_windows,
)
from climate_indicate.quality import (
    check_daily_axis,
    check_units,
    count_missing_days,
    get_year_start_freq,
    validate_rain_values,
)

# 1 mm (ETCCDI). The margin keeps days equal to a threshold in float32 data.
WET_DAY = 1.0 * (1 - THRESHOLD_MARGIN)


def _prepare_rain(pr: xr.DataArray) -> xr.DataArray:
    check_daily_axis(pr)
    check_units(pr, "mm d-1")
    return validate_rain_values(pr).astype(float)


def calculate_rx_nday(
    pr: xr.DataArray, year_start_month: int = 1, *, days: int
) -> xr.Dataset:
    """Compute yearly highest rainfall over a number of days, such as rx1day or rx5day.

    A window needs all its days and belongs to the year of its last day.
    """
    pr = _prepare_rain(pr)
    freq = get_year_start_freq(year_start_month)
    highest = sum_windows(pr, days).resample(time=freq).max()
    return build_yearly_result(
        {f"rx{days}day": (highest, "mm")}, count_missing_days(pr, freq)
    )


def calculate_prcptot(pr: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute yearly rainfall on wet days (1 mm or more)."""
    pr = _prepare_rain(pr)
    freq = get_year_start_freq(year_start_month)
    total = pr.where(pr >= WET_DAY).resample(time=freq).sum()
    return build_yearly_result({"prcptot": (total, "mm")}, count_missing_days(pr, freq))


def calculate_sdii(pr: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute mean rainfall per wet day of each year."""
    pr = _prepare_rain(pr)
    freq = get_year_start_freq(year_start_month)
    sdii = pr.where(pr >= WET_DAY).resample(time=freq).mean()
    return build_yearly_result({"sdii": (sdii, "mm d-1")}, count_missing_days(pr, freq))


def calculate_rain_days(
    pr: xr.DataArray, thresholds: Sequence[float], year_start_month: int = 1
) -> xr.Dataset:
    """Count days of each year with rainfall at or above each threshold in mm."""
    check_threshold(*thresholds)
    pr = _prepare_rain(pr)
    freq = get_year_start_freq(year_start_month)
    counts = {
        f"r{threshold:.15g}mm": (
            (pr >= threshold * (1 - THRESHOLD_MARGIN)).resample(time=freq).sum(),
            "d",
        )
        for threshold in thresholds
    }
    missing = count_missing_days(pr, freq)
    result = build_yearly_result(counts, missing)
    return result.rename(
        {f"{next(iter(counts))}_missing_days": "rain_days_missing_days"}
    )


def calculate_cdd(pr: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute the longest dry spell (below 1 mm) reached on any day of each year.

    A spell keeps its length across the start of the year; a missing day ends it.
    """
    pr = _prepare_rain(pr)
    freq = get_year_start_freq(year_start_month)
    cdd = count_run_length(pr < WET_DAY).resample(time=freq).max()
    return build_yearly_result({"cdd": (cdd, "d")}, count_missing_days(pr, freq))


def calculate_cwd(pr: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute the longest wet spell (1 mm or more) reached on any day of each year."""
    pr = _prepare_rain(pr)
    freq = get_year_start_freq(year_start_month)
    cwd = count_run_length(pr >= WET_DAY).resample(time=freq).max()
    return build_yearly_result({"cwd": (cwd, "d")}, count_missing_days(pr, freq))


def calculate_heavy_rain(
    pr: xr.DataArray,
    reference_period: tuple[int, int],
    year_start_month: int = 1,
    *,
    percentile: int,
) -> xr.Dataset:
    """Compute rain on days above a percentile of reference wet days (r95p, r99p).

    Yearly amount, share of the wet-day total, number of days, and the threshold.
    """
    check_percentage("percentile", percentile)
    pr = _prepare_rain(pr)
    freq = get_year_start_freq(year_start_month)
    threshold = calculate_reference_quantile(
        pr, reference_period, percentile / 100, WET_DAY
    )
    has_threshold = threshold.notnull()
    is_heavy = pr > threshold * (1 + THRESHOLD_MARGIN)
    heavy = pr.where(is_heavy).resample(time=freq).sum().where(has_threshold)
    total = pr.where(pr >= WET_DAY).resample(time=freq).sum()
    days = is_heavy.resample(time=freq).sum().where(has_threshold)
    name = f"r{percentile}p"
    result = build_yearly_result(
        {
            name: (heavy, "mm"),
            f"{name}_percent": (100 * heavy / total.where(total > 0), "%"),
            f"{name}_days": (days, "d"),
        },
        count_missing_days(pr, freq),
    )
    limit = threshold.broadcast_like(heavy).transpose(*heavy.dims)
    return result.assign({f"{name}_threshold": set_units(limit, "mm")})
