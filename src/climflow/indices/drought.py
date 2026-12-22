"""Calculate monthly precipitation and the standardized precipitation index."""

from collections.abc import Sequence

import numpy as np
import xarray as xr
from climate_indices import compute
from climate_indices.drought import indices as climate_indices

from climflow.quality import (
    calculate_valid_fraction,
    check_daily_axis,
    check_precipitation_units,
    check_reference_coverage,
    validate_rain_values,
)


def _calculate_monthly_rainfall(pr: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]:
    fraction = calculate_valid_fraction(pr, "MS")
    totals = pr.resample(time="MS").sum().where(fraction == 1)
    return totals.assign_attrs(units="mm"), fraction


def calculate_monthly_total(pr: xr.DataArray) -> xr.DataArray:
    """Return rainfall in mm for complete calendar months and NaN otherwise."""
    check_daily_axis(pr)
    check_precipitation_units(pr)
    pr = validate_rain_values(pr)
    totals, _ = _calculate_monthly_rainfall(pr)
    return totals


def find_unreliable_months(reference_totals: np.ndarray) -> np.ndarray:
    """Return a boolean array of length 12, True where SPI must be NaN.

    reference_totals has shape (reference years, 12): accumulated rainfall in mm
    per calendar month, NaN where the accumulation is incomplete.
    Column 0 is January and column 11 is December.
    """
    too_few_years = np.isfinite(reference_totals).mean(axis=0) < 0.8
    never_wet = ~(reference_totals > 0).any(axis=0)
    return too_few_years | never_wet


def _standardize_series(
    monthly: np.ndarray, scale: int, first_year: int, reference_period: tuple[int, int]
) -> np.ndarray:
    spi = climate_indices.spi(
        monthly,
        scale,
        climate_indices.Distribution.gamma,
        first_year,
        *reference_period,
        compute.Periodicity.monthly,
    )
    start, end = reference_period
    accumulated = compute.sum_to_scale(monthly, scale)
    reference = accumulated[(start - first_year) * 12 : (end + 1 - first_year) * 12]
    unreliable = find_unreliable_months(reference.reshape(-1, 12))
    return np.where(unreliable[np.arange(spi.size) % 12], np.nan, spi)


def calculate_spi(
    pr: xr.DataArray, scales: Sequence[int], reference_period: tuple[int, int]
) -> xr.Dataset:
    """Calculate monthly SPI and valid-day fractions at each accumulation scale."""
    check_daily_axis(pr)
    check_precipitation_units(pr)
    pr = validate_rain_values(pr)
    check_reference_coverage(pr, reference_period)
    start, end = reference_period
    months = pr.time.dt.year * 12 + pr.time.dt.month
    required = np.arange(start * 12 + 1, (end + 1) * 12 + 1)
    if not np.isin(required, months.values).all():
        raise ValueError(f"Data must cover every month of {start}-{end}")

    totals, fraction = _calculate_monthly_rainfall(pr)
    first_year = int(totals.time.dt.year[0])
    padding = int(totals.time.dt.month[0]) - 1
    if padding:
        months_from_january = xr.date_range(
            start=f"{first_year:04d}-01-01",
            periods=totals.sizes["time"] + padding,
            freq="MS",
            calendar=pr.time.dt.calendar,
            use_cftime=isinstance(pr.indexes["time"], xr.CFTimeIndex),
        )
        totals = totals.reindex(time=months_from_january)
    if totals.chunks is not None:
        totals = totals.chunk(
            {dim: -1 if dim == "time" else "auto" for dim in totals.dims}
        )

    days = fraction.time.dt.days_in_month
    valid_days = (fraction * days).round()
    result = xr.Dataset()
    for scale in scales:
        spi = xr.apply_ufunc(
            _standardize_series,
            totals,
            kwargs={
                "scale": scale,
                "first_year": first_year,
                "reference_period": reference_period,
            },
            input_core_dims=[["time"]],
            output_core_dims=[["time"]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float],
            keep_attrs=False,
        )
        spi = spi.isel(time=slice(padding, None)).transpose(*fraction.dims)
        coverage = (
            fraction
            if scale == 1
            else valid_days.rolling(time=scale).sum() / days.rolling(time=scale).sum()
        )
        result[f"spi_{scale}"] = spi.assign_attrs(units="1")
        result[f"spi_{scale}_valid_fraction"] = coverage.assign_attrs(units="1")
    return result
