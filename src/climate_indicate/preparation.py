"""Turn tables and arrays in memory into checked daily data."""

from collections.abc import Collection, Sequence
from typing import Any, cast, get_args

import numpy as np
import pandas as pd
import xarray as xr

from climate_indicate.config import HOURLY_VARIABLES, VariableName
from climate_indicate.quality import (
    check_array,
    check_dates,
    check_variable,
    rename_cell_coordinates,
    standardize_daily_time,
    standardize_discharge,
    standardize_hourly_summary,
    standardize_humidity,
    standardize_precipitation,
    standardize_temperature,
)

# Relative; float32 holds -99.9 with an error of about 1e-7.
_CODE_MARGIN = 1e-6
# In steps between packed values: a half, and a little for the rounding of 32 bits.
_STEP_MARGIN = 0.55
# Kinds of dtype of integers and decimals, in NumPy and in pandas.
_NUMBER_KINDS = "iuf"


def is_text(value: object) -> bool:
    """Tell whether value is text with something in it."""
    return isinstance(value, str) and bool(value.strip())


def check_variable_names(names: Collection[object]) -> None:
    """Require one or more names of variables that the library knows."""
    known = get_args(VariableName)
    if not names:
        raise ValueError(f"Name at least one variable: {', '.join(known)}")
    for name in names:
        if name not in known:
            raise ValueError(
                f"Unknown variable {name!r}; choose from {', '.join(known)}"
            )


def calculate_day_steps(dates: pd.Index) -> pd.Series:
    """Return the time from each date to the next, in days."""
    steps = pd.TimedeltaIndex(np.diff(dates.to_numpy()))
    return pd.Series(steps.total_seconds() / 86400)


def check_daily_steps(source: str, dates: pd.DatetimeIndex) -> None:
    """Require one value a day at most; the dates are in order.

    Days can be absent, and the hour can change: in UTC, midnight of a place with
    summer time moves by an hour. Values less than half a day apart are not daily.
    """
    days = dates.floor("D")
    repeated = days.duplicated()
    if repeated.any():
        raise ValueError(
            f"{source}: expected daily data, got more than one value on "
            f"{days[repeated][0]:%Y-%m-%d}"
        )
    shortest = calculate_day_steps(dates).min()
    usual = calculate_day_steps(days).median()
    if shortest < 0.5 or usual > 1:
        raise ValueError(f"{source}: expected daily data")


def arrange_days(da: xr.DataArray, source: str) -> xr.DataArray:
    """Put the days in order on the first axis; source names the data in errors."""
    da = rename_cell_coordinates(da)
    if "time" not in da.dims and "valid_time" in da.dims:  # new ERA5 files
        da = da.drop_vars("time", errors="ignore").rename(valid_time="time")
    if "time" not in da.dims:
        found = ", ".join(map(str, da.dims)) or "none"
        raise ValueError(f"{source}: no dimension 'time'; dimensions: {found}")
    if not da.sizes["time"]:
        raise ValueError(f"{source}: no days of data")
    dates = da.indexes.get("time", pd.Index([]))
    if dates.dtype.kind == "M" and not isinstance(dates, pd.DatetimeIndex):
        da = da.assign_coords(time=pd.DatetimeIndex(dates))  # held by pyarrow
    check_dates(da, source)
    da = da.sortby("time").transpose("time", ...)
    # Also a CFTimeIndex, which has the methods of a DatetimeIndex.
    check_daily_steps(source, cast("pd.DatetimeIndex", da.indexes["time"]))
    return da


def _read_pandas(table: pd.Series | pd.DataFrame, variable: str) -> xr.DataArray:
    """Take the index as days and each column of a table as a station."""
    if table.index.dtype.kind != "M" and not isinstance(table.index, xr.CFTimeIndex):
        raise ValueError(
            f"{variable}: no dates in the index of the table; read it with "
            'index_col="date", parse_dates=True, or use pd.to_datetime'
        )
    columns = table.to_frame() if isinstance(table, pd.Series) else table
    if table.ndim == 2 and columns.columns.nlevels > 1:
        raise ValueError(
            f"{variable}: {columns.columns.nlevels} levels of columns; choose one, "
            f"such as table[{columns.columns[0][0]!r}]"
        )
    repeated = columns.columns[columns.columns.duplicated()]
    if not repeated.empty:
        raise ValueError(f"{variable}: more than one column {repeated[0]!r}")
    for name, dtype in columns.dtypes.items():
        if dtype.kind not in _NUMBER_KINDS:
            raise ValueError(f"{variable}: column {name!r} holds {dtype}, not numbers")
        if table.ndim == 2 and name in get_args(VariableName):
            raise ValueError(
                f"{variable}: column {name!r} is a variable, not a station; "
                f"give one column, such as table[{name!r}]"
            )
    return xr.DataArray(table.astype(float), dims=("time", "station")[: table.ndim])


def _create_array(data: object, variable: str, time: Any) -> xr.DataArray:
    if isinstance(data, np.ndarray):
        if time is None:
            raise ValueError(
                "time: give the days of a NumPy array, such as "
                'pd.date_range("2001-01-01", "2001-12-31")'
            )
        days = pd.Index(time, name="time")
        return xr.DataArray(data).rename(dim_0="time").assign_coords(time=days)
    if time is not None:
        raise ValueError(
            "time: only for NumPy arrays; pandas and xarray data hold their days"
        )
    if isinstance(data, pd.Series | pd.DataFrame):
        return _read_pandas(data, variable)
    if isinstance(data, xr.Dataset):
        check_array(data)  # raises, with the variables to choose from
    if not isinstance(data, xr.DataArray):
        raise TypeError(
            "Expected a pandas table, a NumPy array or an xarray.DataArray, got "
            f"{type(data).__name__}"
        )
    return data


def _remove_codes(da: xr.DataArray, missing: float | Sequence[float]) -> xr.DataArray:
    """Replace the codes of missing values by NaN."""
    codes = np.atleast_1d(missing)
    if not np.issubdtype(codes.dtype, np.number) or not np.isfinite(codes).all():
        raise ValueError(f"missing: expected numbers such as -99, got {missing!r}")
    # A file turns the numbers it stores into values with a factor and an offset.
    scale, offset = (
        abs(float(np.ravel(da.encoding.get(key, 0))[0]))
        for key in ("scale_factor", "add_offset")
    )
    packed = scale and np.dtype(da.encoding.get("dtype", float)).kind in "iu"
    for code in codes.astype(float):
        if packed:  # the code itself was rounded, by half a step at most
            margin = max(abs(code) * _CODE_MARGIN, scale * _STEP_MARGIN)
        else:
            margin = max(abs(code), offset) * _CODE_MARGIN
        da = da.where(abs(da - code) > margin)
    return da


def _standardize_values(
    da: xr.DataArray, variable: str, units: str | None
) -> xr.DataArray:
    if variable == "pr":
        return standardize_precipitation(da, units)
    if variable == "q":
        return standardize_discharge(da, units)
    if variable == "hurs":
        return standardize_humidity(da, units)
    if variable in HOURLY_VARIABLES.values():
        return standardize_hourly_summary(da, variable, units)
    return standardize_temperature(da, variable, units)


def prepare(
    data: pd.Series | pd.DataFrame | np.ndarray | xr.DataArray,
    variable: str,
    units: str | None = None,
    *,
    time: Any = None,
    missing: float | Sequence[float] = (),
) -> xr.DataArray:
    """Turn daily values in memory into the input of the index functions.

    A pandas index holds the days, and each column of a table is a station. For a
    NumPy array, give the days in time; its first axis is time. variable is a name
    such as "pr" and units its units in the data, such as "mm d-1"; an xarray array
    may carry them itself. missing lists codes of missing values, such as -99.

    The result has every day in order, NaN for absent days, converted units and
    checked values.
    """
    check_variable_names([variable])
    if units is not None and not is_text(units):
        raise ValueError(f"units: expected text such as 'mm d-1', got {units!r}")
    da = _create_array(data, variable, time)
    check_variable(da, variable)
    if da.dtype.kind not in _NUMBER_KINDS:
        raise ValueError(f"{variable}: values are {da.dtype}, not numbers")
    da = _remove_codes(arrange_days(da, variable), missing)
    return _standardize_values(standardize_daily_time(da), variable, units)
