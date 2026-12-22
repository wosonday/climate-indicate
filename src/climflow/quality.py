"""Normalize precipitation and measure daily data coverage."""

from datetime import timedelta
from tokenize import TokenError

import numpy as np
import pandas as pd
import xarray as xr
from pint import Unit
from pint.errors import PintError
from xclim.core.units import convert_units_to, units2pint

YEAR_START_FREQS = (
    "YS-JAN",
    "YS-FEB",
    "YS-MAR",
    "YS-APR",
    "YS-MAY",
    "YS-JUN",
    "YS-JUL",
    "YS-AUG",
    "YS-SEP",
    "YS-OCT",
    "YS-NOV",
    "YS-DEC",
)


def _parse_precipitation_units(
    units: str, *, has_fallback: bool = False
) -> Unit | None:
    try:  # boundary: parse
        parsed = units2pint(units)
    except (PintError, ValueError, TokenError, NotImplementedError) as error:
        if has_fallback:
            return None
        raise ValueError(f"Invalid precipitation units {units!r}") from error
    if not parsed.is_compatible_with(units2pint("mm d-1"), "hydro"):
        raise ValueError(f"Invalid precipitation units {units!r}")
    return parsed


def standardize_precipitation(
    da: xr.DataArray, declared_units: str | None = None
) -> xr.DataArray:
    """Convert to mm d-1 and reject infinities and values below -0.01 mm d-1."""
    file_units = da.attrs.get("units")
    if not file_units and declared_units is None:
        raise ValueError("Missing precipitation units")
    declared = (
        _parse_precipitation_units(declared_units) if declared_units is not None else None
    )
    if file_units:
        parsed = _parse_precipitation_units(file_units, has_fallback=declared is not None)
        if parsed is None:
            file_units = None
        elif declared is not None and parsed != declared:
            raise ValueError(
                f"File units {file_units} conflict with declared units {declared_units}"
            )

    da = da.assign_attrs(units=file_units or declared_units)
    pr = convert_units_to(da, "mm d-1", context="hydro")
    reduce_dims = [dim for dim in pr.dims if dim != "station"]
    checks = xr.Dataset(
        {
            "infinite": (abs(pr) == np.inf).any(dim=reduce_dims),
            "negative": (pr < -0.01).any(dim=reduce_dims),
        }
    ).compute()
    for key, message in (
        ("infinite", "Found infinite precipitation"),
        ("negative", "Found negative precipitation below -0.01 mm d-1"),
    ):
        invalid = checks[key]
        if not invalid.any():
            continue
        if "station" in pr.dims:
            stations = pr["station"].isel(station=invalid).values
            message += f" at stations {', '.join(map(str, stations))}"
        raise ValueError(message)
    return pr.clip(min=0).rename("pr").assign_attrs(units="mm d-1")


def _validate_rain_block(values: np.ndarray) -> np.ndarray:
    if np.isinf(values).any():
        raise ValueError("Found infinite precipitation")
    if (values < -0.01).any():
        raise ValueError("Found negative precipitation below -0.01 mm d-1")
    return np.clip(values, 0, None)


def validate_rain_values(pr: xr.DataArray) -> xr.DataArray:
    """Apply the value rules block by block; lazy input raises when computed."""
    return xr.apply_ufunc(
        _validate_rain_block,
        pr,
        dask="parallelized",
        output_dtypes=[pr.dtype],
        keep_attrs=True,
    )


def _validate_range_block(
    values: np.ndarray, low: float, high: float, label: str
) -> np.ndarray:
    if ((values < low) | (values > high)).any():
        raise ValueError(f"Found {label} outside {low:g} to {high:g}")
    return values


def _validate_range(
    da: xr.DataArray, low: float, high: float, label: str
) -> xr.DataArray:
    return xr.apply_ufunc(
        _validate_range_block,
        da,
        kwargs={"low": low, "high": high, "label": label},
        dask="parallelized",
        output_dtypes=[da.dtype],
        keep_attrs=True,
    )


def validate_temperature_values(da: xr.DataArray) -> xr.DataArray:
    """Reject temperatures outside -90 to 60 degC; lazy input raises when computed."""
    return _validate_range(da, -90, 60, "temperature (degC)")


def validate_humidity_values(hurs: xr.DataArray) -> xr.DataArray:
    """Reject humidity outside 0 to 105% and lower 100-105% to 100%."""
    checked = _validate_range(hurs, 0, 105, "relative humidity (%)")
    return checked.clip(max=100, keep_attrs=True)


def check_daily_axis(pr: xr.DataArray) -> None:
    """Require consecutive daily timestamps in the source calendar."""
    dates = pr.indexes.get("time")
    if (
        not isinstance(dates, (pd.DatetimeIndex, xr.CFTimeIndex))
        or dates.empty
        or not np.all((dates[1:] - dates[:-1]) == timedelta(days=1))
    ):
        raise ValueError("Expected a continuous daily time axis")


def check_precipitation_units(pr: xr.DataArray) -> None:
    """Require daily precipitation units to be normalized to mm d-1."""
    units = pr.attrs.get("units")
    if units != "mm d-1":
        raise ValueError(f"Expected precipitation units 'mm d-1', got {units!r}")


def check_reference_coverage(
    pr: xr.DataArray, reference_period: tuple[int, int]
) -> None:
    """Require the time axis to span both reference years in the source calendar."""
    start, end = reference_period
    dates = pr.indexes["time"]
    message = f"Data must cover the full reference period {start}-{end}"
    if not len(dates) or start > end:
        raise ValueError(message)
    first, last = dates[0], dates[-1]
    december_end = 30 if pr.time.dt.calendar == "360_day" else 31
    first_date = (first.year, first.month, first.day)
    last_date = (last.year, last.month, last.day)
    if first_date > (start, 1, 1) or last_date < (end, 12, december_end):
        raise ValueError(message)


def standardize_daily_time(da: xr.DataArray) -> xr.DataArray:
    """Sort by day, reject duplicate dates and fill absent days with NaN."""
    daily = da.assign_coords(time=da.time.dt.floor("D")).sortby("time")
    dates = daily.indexes["time"]
    duplicates = dates.duplicated()
    if duplicates.any():
        raise ValueError(f"Duplicate day {dates[duplicates][0]:%Y-%m-%d}")
    days = xr.date_range(
        start=dates[0],
        end=dates[-1],
        freq="D",
        calendar=daily.time.dt.calendar,
        use_cftime=isinstance(dates, xr.CFTimeIndex),
    )
    return daily.reindex(time=days)


def _count_days(da: xr.DataArray, freq: str) -> tuple[xr.DataArray, xr.DataArray]:
    """Return valid and calendar days in each full month or year."""
    if freq != "MS" and freq not in YEAR_START_FREQS:
        raise ValueError(f"Expected MS or YS-JAN through YS-DEC, got {freq}")
    valid = da.resample(time=freq).count().fillna(0)
    starts = valid.indexes["time"]
    # One extra boundary gives the full length of the last, possibly partial period.
    edges = xr.date_range(
        start=starts[0],
        periods=len(starts) + 1,
        freq=freq,
        calendar=da.time.dt.calendar,
        use_cftime=isinstance(starts, xr.CFTimeIndex),
    )
    expected = xr.DataArray(edges, dims="time").diff("time", label="lower").dt.days
    return valid, expected


def calculate_valid_fraction(da: xr.DataArray, freq: str) -> xr.DataArray:
    """Count valid days as a fraction of each full calendar month or year."""
    valid, expected = _count_days(da, freq)
    fraction = valid / expected
    fraction.attrs = {"units": "1"}
    return fraction


def count_missing_days(da: xr.DataArray, freq: str) -> xr.DataArray:
    """Count days without a value, including days outside a partial period."""
    valid, expected = _count_days(da, freq)
    missing = expected - valid
    missing.attrs = {"units": "d"}
    return missing


def check_units(da: xr.DataArray, expected: str) -> None:
    """Require units already normalized by the reader."""
    units = da.attrs.get("units")
    if units != expected:
        raise ValueError(f"Expected units {expected!r}, got {units!r}")
