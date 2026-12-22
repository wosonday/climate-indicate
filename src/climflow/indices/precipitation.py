"""Precipitation extreme indices."""

import xarray as xr

from climflow.quality import (
    YEAR_START_FREQS,
    calculate_valid_fraction,
    check_daily_axis,
    check_precipitation_units,
    validate_rain_values,
)


def calculate_rx5day(pr: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute annual maximum 5-day precipitation total and valid day fraction.

    Expects daily precipitation in ``mm d-1`` and returns ``rx5day`` in ``mm``.
    Each 5-day rolling window belongs to the year of its last day.
    """
    check_daily_axis(pr)
    check_precipitation_units(pr)
    pr = validate_rain_values(pr)
    if not 1 <= year_start_month <= 12:
        raise ValueError(
            f"year_start_month must be between 1 and 12, got {year_start_month}"
        )
    freq = YEAR_START_FREQS[year_start_month - 1]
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
