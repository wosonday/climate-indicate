"""Normalize precipitation and measure daily data coverage."""

from tokenize import TokenError

import xarray as xr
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


def standardize_precipitation(
    da: xr.DataArray, declared_units: str | None = None
) -> xr.DataArray:
    """Convert precipitation to mm d-1 and reject values below -0.01 mm d-1."""
    file_units = da.attrs.get("units")
    if not file_units and not declared_units:
        raise ValueError("Missing precipitation units")
    if file_units:
        try:  # boundary: parse
            parsed = units2pint(file_units)
        except (PintError, ValueError, TokenError, NotImplementedError) as error:
            if not declared_units:
                raise ValueError(
                    f"Invalid precipitation units {file_units!r}"
                ) from error
            file_units = None
        else:
            if declared_units and parsed != units2pint(declared_units):
                raise ValueError(
                    f"File units {file_units} conflict with declared units "
                    f"{declared_units}"
                )

    da = da.assign_attrs(units=file_units or declared_units)
    pr = convert_units_to(da, "mm d-1", context="hydro")
    reduce_dims = [dim for dim in pr.dims if dim != "station"]
    invalid = (pr < -0.01).any(dim=reduce_dims).compute()
    if invalid.any():
        message = "Found negative precipitation below -0.01 mm d-1"
        if "station" in pr.dims:
            stations = pr["station"].isel(station=invalid).values
            message += f" at stations {', '.join(map(str, stations))}"
        raise ValueError(message)
    return pr.clip(min=0).rename("pr").assign_attrs(units="mm d-1")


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


def calculate_valid_fraction(da: xr.DataArray, freq: str) -> xr.DataArray:
    """Count valid days as a fraction of each full calendar month or year."""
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
    return valid / expected
