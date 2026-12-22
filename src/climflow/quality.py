"""Normalize precipitation and measure daily data coverage."""

import xarray as xr
from xclim.core.units import convert_units_to, units2pint

_YEAR_STARTS = {
    f"YS-{month}"
    for month in [
        "JAN",
        "FEB",
        "MAR",
        "APR",
        "MAY",
        "JUN",
        "JUL",
        "AUG",
        "SEP",
        "OCT",
        "NOV",
        "DEC",
    ]
}


def standardize_precipitation(
    da: xr.DataArray, declared_units: str | None = None
) -> xr.DataArray:
    """Convert precipitation to mm d-1 and reject values below -0.01 mm d-1."""
    file_units = da.attrs.get("units")
    if not file_units and not declared_units:
        raise ValueError("Missing precipitation units")
    if (
        file_units
        and declared_units
        and units2pint(file_units) != units2pint(declared_units)
    ):
        raise ValueError(
            f"File units {file_units} conflict with declared units {declared_units}"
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
    if freq != "MS" and freq not in _YEAR_STARTS:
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
