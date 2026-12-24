"""Calculate monthly rainfall and the standardized precipitation and runoff indices."""

from collections.abc import Sequence

import numpy as np
import xarray as xr
from climate_indices import compute
from climate_indices.drought import indices as climate_indices

from climate_indicate.indices.common import (
    MIN_REFERENCE_SHARE,
    count_run_length,
    gather_time,
    set_units,
)
from climate_indicate.quality import (
    calculate_valid_fraction,
    check_daily_axis,
    check_reference_coverage,
    check_units,
    get_year_start_freq,
    validate_discharge_values,
    validate_rain_values,
)

MIN_VARIATION = 1e-6  # of the highest total; below it a gamma fit is rounding error
# Column and highest index value of drought, severe and extreme months (McKee, 1993).
DROUGHT_LEVELS = {"months": -1.0, "severe_months": -1.5, "extreme_months": -2.0}


def _calculate_monthly_sums(daily: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]:
    # Float32 sums depend on the chunks and lose small differences between years.
    daily = daily.astype(float)
    fraction = calculate_valid_fraction(daily, "MS")
    return daily.resample(time="MS").sum().where(fraction == 1), fraction


def calculate_monthly_total(pr: xr.DataArray) -> xr.DataArray:
    """Return rainfall in mm for complete calendar months and NaN otherwise."""
    check_daily_axis(pr)
    check_units(pr, "mm d-1")
    pr = validate_rain_values(pr)
    totals, _ = _calculate_monthly_sums(pr)
    return set_units(totals, "mm")


def find_unreliable_months(reference_totals: np.ndarray) -> np.ndarray:
    """Return a boolean array of length 12, True where the index must be NaN.

    reference_totals has shape (reference years, 12): accumulated rainfall or runoff
    per calendar month, NaN where the accumulation is incomplete.
    Column 0 is January and column 11 is December. A month that is dry in over half
    of its valid years would get a positive index, which means wet, when it is dry.
    A month whose wet years are all alike has no distribution to compare with.
    """
    is_valid = np.isfinite(reference_totals)
    too_few_years = is_valid.mean(axis=0) < MIN_REFERENCE_SHARE
    mostly_dry = 2 * (reference_totals == 0).sum(axis=0) > is_valid.sum(axis=0)
    is_wet = is_valid & (reference_totals > 0)
    highest = np.where(is_wet, reference_totals, -np.inf).max(axis=0)
    lowest = np.where(is_wet, reference_totals, np.inf).min(axis=0)
    never_varies = highest - lowest <= MIN_VARIATION * highest
    return too_few_years | mostly_dry | never_varies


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
    check_units(pr, "mm d-1")
    return _standardize(validate_rain_values(pr), scales, reference_period, "spi")


def calculate_sri(
    q: xr.DataArray, scales: Sequence[int], reference_period: tuple[int, int]
) -> xr.Dataset:
    """Calculate the standardized runoff index: the SPI method on monthly flow volume."""
    check_daily_axis(q)
    check_units(q, "m3 s-1")
    return _standardize(validate_discharge_values(q), scales, reference_period, "sri")


def _standardize(
    daily: xr.DataArray,
    scales: Sequence[int],
    reference_period: tuple[int, int],
    name: str,
) -> xr.Dataset:
    check_reference_coverage(daily, reference_period)
    start, end = reference_period
    months = daily.time.dt.year * 12 + daily.time.dt.month
    required = np.arange(start * 12 + 1, (end + 1) * 12 + 1)
    if not np.isin(required, months.values).all():
        raise ValueError(f"Data must cover every month of {start}-{end}")

    totals, fraction = _calculate_monthly_sums(daily)
    first_year = int(totals.time.dt.year[0])
    padding = int(totals.time.dt.month[0]) - 1
    if padding:
        months_from_january = xr.date_range(
            start=f"{first_year:04d}-01-01",
            periods=totals.sizes["time"] + padding,
            freq="MS",
            calendar=daily.time.dt.calendar,
            use_cftime=isinstance(daily.indexes["time"], xr.CFTimeIndex),
        )
        totals = totals.reindex(time=months_from_january)
    totals = gather_time(totals)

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
        result[f"{name}_{scale}"] = spi.assign_attrs(units="1")
        result[f"{name}_{scale}_valid_fraction"] = coverage.assign_attrs(units="1")
    return result


def _summarize_drought(index: xr.DataArray, year_start_month: int) -> xr.Dataset:
    """Summarize a monthly standardized index by year; an undefined month gives NaN."""
    name = f"{str(index.name).split('_')[0]}_drought"
    freq = get_year_start_freq(year_start_month)
    missing = 12 - index.resample(time=freq).count()
    is_dry = index <= DROUGHT_LEVELS["months"]
    yearly = {
        **{
            key: ((index <= level).resample(time=freq).sum(), "months")
            for key, level in DROUGHT_LEVELS.items()
        },
        "longest": (count_run_length(is_dry).resample(time=freq).max(), "months"),
        "severity": ((-index).where(is_dry).resample(time=freq).sum(), "1"),
        "lowest": (index.resample(time=freq).min(), "1"),
    }
    result = xr.Dataset(
        {
            f"{name}_{key}": values.where(missing == 0).assign_attrs(units=units)
            for key, (values, units) in yearly.items()
        }
    )
    return result.assign(
        {f"{name}_missing_months": missing.assign_attrs(units="months")}
    )


def calculate_spi_drought(
    pr: xr.DataArray,
    scale: int,
    reference_period: tuple[int, int],
    year_start_month: int = 1,
) -> xr.Dataset:
    """Summarize meteorological drought of each year from SPI at one scale.

    Months at or below -1 (drought), -1.5 (severe) and -2 (extreme), the longest run
    of drought months (kept across the start of the year), their summed deficit and
    the lowest value.
    """
    spi = calculate_spi(pr, [scale], reference_period)
    return _summarize_drought(spi[f"spi_{scale}"], year_start_month)


def calculate_sri_drought(
    q: xr.DataArray,
    scale: int,
    reference_period: tuple[int, int],
    year_start_month: int = 1,
) -> xr.Dataset:
    """Summarize streamflow drought of each year from SRI, as calculate_spi_drought."""
    sri = calculate_sri(q, [scale], reference_period)
    return _summarize_drought(sri[f"sri_{scale}"], year_start_month)
