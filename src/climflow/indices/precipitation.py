"""Precipitation extreme indices."""

from collections.abc import Sequence

import xarray as xr

from climflow.indices.common import (
    THRESHOLD_MARGIN,
    build_yearly_result,
    calculate_reference_quantile,
    count_run_length,
)
from climflow.quality import (
    calculate_valid_fraction,
    check_daily_axis,
    check_precipitation_units,
    count_missing_days,
    get_year_start_freq,
    validate_rain_values,
)

WET_DAY = 1.0  # mm, ETCCDI


def _prepare_rain(pr: xr.DataArray) -> xr.DataArray:
    check_daily_axis(pr)
    check_precipitation_units(pr)
    return validate_rain_values(pr).astype(float)


def calculate_rx5day(pr: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute annual maximum 5-day precipitation total and valid day fraction.

    Expects daily precipitation in ``mm d-1`` and returns ``rx5day`` in ``mm``.
    Each 5-day rolling window belongs to the year of its last day.
    """
    check_daily_axis(pr)
    check_precipitation_units(pr)
    pr = validate_rain_values(pr)
    freq = get_year_start_freq(year_start_month)
    valid_fraction = calculate_valid_fraction(pr, freq)
    rx5day = (
        pr.rolling(time=5)
        .sum()
        .resample(time=freq)
        .max()
        .where(valid_fraction >= 1.0)
        .assign_attrs(units="mm")
    )
    return xr.Dataset({"rx5day": rx5day, "rx5day_valid_fraction": valid_fraction})


def calculate_rx1day(pr: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute yearly highest daily rainfall."""
    pr = _prepare_rain(pr)
    freq = get_year_start_freq(year_start_month)
    rx1day = pr.resample(time=freq).max()
    return build_yearly_result({"rx1day": (rx1day, "mm")}, count_missing_days(pr, freq))


def calculate_rx3day(pr: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute yearly highest 3-day rainfall; a window belongs to its last day."""
    pr = _prepare_rain(pr)
    freq = get_year_start_freq(year_start_month)
    rx3day = pr.rolling(time=3).sum().resample(time=freq).max()
    return build_yearly_result({"rx3day": (rx3day, "mm")}, count_missing_days(pr, freq))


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
    pr = _prepare_rain(pr)
    freq = get_year_start_freq(year_start_month)
    counts = {
        f"r{threshold:.15g}mm": ((pr >= threshold).resample(time=freq).sum(), "d")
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


def _calculate_heavy_rain(
    pr: xr.DataArray,
    reference_period: tuple[int, int],
    year_start_month: int,
    percentile: int,
) -> xr.Dataset:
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
    return result.assign({f"{name}_threshold": limit.assign_attrs(units="mm")})


def calculate_r95p(
    pr: xr.DataArray, reference_period: tuple[int, int], year_start_month: int = 1
) -> xr.Dataset:
    """Compute rain on days above the 95th percentile of reference wet days."""
    return _calculate_heavy_rain(pr, reference_period, year_start_month, 95)


def calculate_r99p(
    pr: xr.DataArray, reference_period: tuple[int, int], year_start_month: int = 1
) -> xr.Dataset:
    """Compute rain on days above the 99th percentile of reference wet days."""
    return _calculate_heavy_rain(pr, reference_period, year_start_month, 99)
