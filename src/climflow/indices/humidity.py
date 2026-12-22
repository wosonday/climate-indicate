"""Humidity indices: mean relative humidity, VPD and Heat Index."""

import xarray as xr
from xclim import compute

from climflow.quality import (
    YEAR_START_FREQS,
    check_daily_axis,
    check_units,
    count_missing_days,
    validate_humidity_values,
    validate_temperature_values,
)

MAX_MONTHLY_MISSING_DAYS = 3
MAX_YEARLY_MISSING_DAYS = 15


def _prepare_temperature_humidity(
    tas: xr.DataArray, hurs: xr.DataArray
) -> tuple[xr.DataArray, xr.DataArray]:
    check_daily_axis(tas)
    check_daily_axis(hurs)
    check_units(tas, "degC")
    check_units(hurs, "%")
    if set(tas.dims) != set(hurs.dims):
        raise ValueError(
            f"Expected matching dimensions for tas and hurs, got {tas.dims} and {hurs.dims}"
        )
    tas, hurs = xr.align(tas, hurs, join="exact")
    return validate_temperature_values(tas), validate_humidity_values(hurs)


def _count_pair_missing_days(
    tas: xr.DataArray, hurs: xr.DataArray, freq: str
) -> xr.DataArray:
    return count_missing_days(tas.where(hurs.notnull()), freq)


def calculate_hurs_mean(hurs: xr.DataArray) -> xr.Dataset:
    """Compute monthly mean relative humidity (%) and missing-day count."""
    check_daily_axis(hurs)
    check_units(hurs, "%")
    hurs = validate_humidity_values(hurs)
    missing_days = count_missing_days(hurs, "MS")
    hurs_mean = (
        hurs.resample(time="MS")
        .mean()
        .where(missing_days <= MAX_MONTHLY_MISSING_DAYS)
        .assign_attrs(units="%")
    )
    return xr.Dataset(
        {
            "hurs_mean": hurs_mean,
            "hurs_mean_missing_days": missing_days,
        }
    )


def calculate_vpd(tas: xr.DataArray, hurs: xr.DataArray) -> xr.Dataset:
    """Compute monthly mean daily vapor pressure deficit (kPa) and missing-day count."""
    tas, hurs = _prepare_temperature_humidity(tas, hurs)
    missing_days = _count_pair_missing_days(tas, hurs, "MS")
    daily_vpd = compute.vapor_pressure_deficit(tas, hurs) / 1000.0
    vpd = (
        daily_vpd.resample(time="MS")
        .mean()
        .where(missing_days <= MAX_MONTHLY_MISSING_DAYS)
        .assign_attrs(units="kPa")
    )
    return xr.Dataset({"vpd": vpd, "vpd_missing_days": missing_days})


def calculate_heat_index(
    tas: xr.DataArray,
    hurs: xr.DataArray,
    threshold: float = 41.0,
    year_start_month: int = 1,
) -> xr.Dataset:
    """Compute yearly maximum Heat Index (degC), threshold exceedance days and missing days."""
    tas, hurs = _prepare_temperature_humidity(tas, hurs)
    if not 1 <= year_start_month <= 12:
        raise ValueError(
            f"year_start_month must be between 1 and 12, got {year_start_month}"
        )
    freq = YEAR_START_FREQS[year_start_month - 1]
    missing_days = _count_pair_missing_days(tas, hurs, freq)
    valid_year = missing_days <= MAX_YEARLY_MISSING_DAYS
    daily_hi = compute.heat_index(tas, hurs)
    heat_index_max = (
        daily_hi.resample(time=freq)
        .max()
        .where(valid_year)
        .assign_attrs(units="degC")
    )
    heat_index_days = (
        (daily_hi >= threshold)
        .resample(time=freq)
        .sum()
        .where(valid_year)
        .assign_attrs(units="d")
    )
    return xr.Dataset(
        {
            "heat_index_max": heat_index_max,
            "heat_index_days": heat_index_days,
            "heat_index_missing_days": missing_days,
        }
    )
