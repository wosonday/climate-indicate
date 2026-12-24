"""Humidity indices: mean relative humidity, VPD and Heat Index."""

import xarray as xr
from xclim import compute

from climate_indicate.indices.common import MAX_MISSING_DAYS_PER_YEAR, check_threshold
from climate_indicate.quality import (
    TEMPERATURE_MARGIN,
    align_exact,
    check_daily_axis,
    check_units,
    check_variable,
    count_missing_days,
    get_year_start_freq,
    reject_fractions,
    validate_hourly_summary,
    validate_humidity_values,
    validate_temperature_values,
)

MAX_MONTHLY_MISSING_DAYS = 3


def _prepare_temperature_humidity(
    tas: xr.DataArray, hurs: xr.DataArray
) -> tuple[xr.DataArray, xr.DataArray]:
    check_daily_axis(tas)
    check_daily_axis(hurs)
    check_units(tas, "degC")
    check_units(hurs, "%")
    check_variable(tas, "tas")
    tas, hurs = align_exact(tas, hurs)
    return validate_temperature_values(tas), validate_humidity_values(hurs)


def _count_pair_missing_days(
    tas: xr.DataArray, hurs: xr.DataArray, freq: str
) -> xr.DataArray:
    return reject_fractions(count_missing_days(tas.where(hurs.notnull()), freq), hurs)


def _calculate_monthly_mean(
    daily: xr.DataArray, missing: xr.DataArray, units: str
) -> xr.DataArray:
    return (
        daily.resample(time="MS")
        .mean()
        .where(missing <= MAX_MONTHLY_MISSING_DAYS)
        .assign_attrs(units=units)
    )


def _summarize_heat_index(
    daily: xr.DataArray, missing: xr.DataArray, threshold: float, freq: str, prefix: str
) -> xr.Dataset:
    valid_year = missing <= MAX_MISSING_DAYS_PER_YEAR
    highest = daily.resample(time=freq).max().where(valid_year)
    is_hot = daily >= threshold - TEMPERATURE_MARGIN
    days = is_hot.resample(time=freq).sum().where(valid_year)
    return xr.Dataset(
        {
            f"{prefix}_max": highest.assign_attrs(units="degC"),
            f"{prefix}_days": days.assign_attrs(units="d"),
            f"{prefix}_missing_days": missing,
        }
    )


def calculate_hurs_mean(hurs: xr.DataArray) -> xr.Dataset:
    """Compute monthly mean relative humidity (%) and missing-day count."""
    check_daily_axis(hurs)
    check_units(hurs, "%")
    hurs = validate_humidity_values(hurs)
    missing_days = reject_fractions(count_missing_days(hurs, "MS"), hurs)
    return xr.Dataset(
        {
            "hurs_mean": _calculate_monthly_mean(hurs, missing_days, "%"),
            "hurs_mean_missing_days": missing_days,
        }
    )


def calculate_vpd(
    tas: xr.DataArray, hurs: xr.DataArray, vpd_hourly: xr.DataArray | None = None
) -> xr.Dataset:
    """Compute monthly mean VPD (kPa) from daily means of temperature and humidity.

    vpd_hourly is an optional daily mean of hourly VPD. It adds vpd_hourly to the
    result and does not change vpd.
    """
    tas, hurs = _prepare_temperature_humidity(tas, hurs)
    missing_days = _count_pair_missing_days(tas, hurs, "MS")
    daily_vpd = compute.vapor_pressure_deficit(tas, hurs) / 1000.0
    result = xr.Dataset(
        {
            "vpd": _calculate_monthly_mean(daily_vpd, missing_days, "kPa"),
            "vpd_missing_days": missing_days,
        }
    )
    if vpd_hourly is not None:
        _, hourly = align_exact(tas, validate_hourly_summary(vpd_hourly, "vpd_hourly"))
        hourly_missing = count_missing_days(hourly, "MS")
        result["vpd_hourly"] = _calculate_monthly_mean(hourly, hourly_missing, "kPa")
        result["vpd_hourly_missing_days"] = hourly_missing
    return result


def calculate_heat_index(
    tas: xr.DataArray,
    hurs: xr.DataArray,
    threshold: float = 41.0,
    year_start_month: int = 1,
    heat_index_hourly: xr.DataArray | None = None,
) -> xr.Dataset:
    """Compute the yearly highest Heat Index (degC) and days at or above threshold.

    The main result uses daily means. heat_index_hourly is an optional daily maximum
    of hourly Heat Index. It adds heat_index_hourly_* and does not change the rest.
    """
    check_threshold(threshold)
    tas, hurs = _prepare_temperature_humidity(tas, hurs)
    freq = get_year_start_freq(year_start_month)
    missing_days = _count_pair_missing_days(tas, hurs, freq)
    # The formula subtracts large terms, which costs float32 most of its digits.
    daily = compute.heat_index(tas.astype(float), hurs.astype(float))
    result = _summarize_heat_index(daily, missing_days, threshold, freq, "heat_index")
    if heat_index_hourly is None:
        return result
    name = "heat_index_hourly"
    _, hourly = align_exact(tas, validate_hourly_summary(heat_index_hourly, name))
    missing = count_missing_days(hourly, freq)
    return result.merge(_summarize_heat_index(hourly, missing, threshold, freq, name))
