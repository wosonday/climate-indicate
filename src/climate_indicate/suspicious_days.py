"""List station temperatures that look wrong, for a person to judge."""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from climate_indicate.config import load_config
from climate_indicate.quality import (
    TEMPERATURE_MARGIN,
    check_daily_axis,
    check_units,
)
from climate_indicate.readers import read_dataset

_TEMPERATURES = ("tasmax", "tasmin", "tas")
WINDOW_DAYS = 7  # on each side of the calendar day
MIN_WINDOW_VALUES = 30
MAX_ROBUST_Z = 6.0
MAX_JUMP = 10.0  # degC
_MIN_SPREAD = 0.5  # degC; keeps a nearly constant series from being flagged


def _calculate_normal(da: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]:
    """Return the median and robust standard deviation of each day's time of year."""
    day = da.time.dt.dayofyear
    length = 360
    if da.time.dt.calendar != "360_day":
        # Number the days as in a leap year, so that a date has one number in all years.
        length = 366
        day = day + ((day > 59) & ~da.time.dt.is_leap_year)
    number = day.values
    values = da.values
    normal, spread = np.full((2, length, *values.shape[1:]), np.nan)
    for i in range(length):
        distance = abs(number - (i + 1))
        near = values[np.minimum(distance, length - distance) <= WINDOW_DAYS]
        has_enough = np.isfinite(near).sum(axis=0) >= MIN_WINDOW_VALUES
        near = near[:, has_enough]
        normal[i, has_enough] = np.nanmedian(near, axis=0)
        deviation = abs(near - normal[i, has_enough])
        spread[i, has_enough] = 1.4826 * np.nanmedian(deviation, axis=0)
    spread = spread.clip(min=_MIN_SPREAD)
    return da.copy(data=normal[number - 1]), da.copy(data=spread[number - 1])


def _find_jumps(da: xr.DataArray) -> xr.DataArray:
    """Mark days far above, or far below, both the day before and the day after."""
    before, after = da - da.shift(time=1), da - da.shift(time=-1)
    limit = MAX_JUMP + TEMPERATURE_MARGIN
    is_high = (before > limit) & (after > limit)
    return is_high | ((before < -limit) & (after < -limit))


def find_suspicious_days(dataset: xr.Dataset) -> pd.DataFrame:
    """Return one row for each station and day with a doubtful temperature.

    reason names the rules that flagged the day. <variable>_normal is the median of
    the 15 days around that date in all years. Nothing is removed or corrected.
    """
    if not isinstance(dataset, xr.Dataset):
        raise TypeError(f"Expected an xarray.Dataset, got {type(dataset).__name__}")
    names = [name for name in _TEMPERATURES if name in dataset]
    if not names:
        raise ValueError("Checking days needs tasmax, tasmin or tas")
    for name in names:
        check_daily_axis(dataset[name])
        check_units(dataset[name], "degC")
        if set(dataset[name].dims) != {"time", "station"}:
            raise ValueError(
                f"{name}: expected dimensions time and station, got "
                f"{', '.join(map(str, dataset[name].dims))}"
            )
    table = xr.Dataset({name: dataset[name].reset_coords(drop=True) for name in names})
    table = table.transpose("time", "station").load()
    rules: dict[str, xr.DataArray] = {}
    if "tasmax" in table and "tasmin" in table:
        rules["tasmax <= tasmin"] = table.tasmax <= table.tasmin + TEMPERATURE_MARGIN
    for name in names:
        normal, spread = _calculate_normal(table[name])
        rules[f"{name} far from normal"] = (
            abs(table[name] - normal) > MAX_ROBUST_Z * spread + TEMPERATURE_MARGIN
        )
        rules[f"{name} jump"] = _find_jumps(table[name])
        table[f"{name}_normal"] = normal.round(1)
    flags = xr.Dataset(rules).to_dataframe(dim_order=("station", "time"))
    reason = flags.apply(lambda flag: np.where(flag, f"{flag.name}; ", "")).sum(axis=1)
    rows = table.to_dataframe(dim_order=("station", "time"))
    rows.insert(0, "reason", reason.str.removesuffix("; "))
    return rows[flags.any(axis=1)].reset_index()


def write_suspicious_days(config_path: Path, output_path: Path) -> Path:
    """Check the stations of a run configuration and write the days as CSV."""
    cfg = load_config(config_path)
    if cfg.input.format != "csv":
        raise ValueError("Checking days needs station CSV input")
    if output_path.exists():
        raise FileExistsError(f"Output file exists: {output_path}")
    with read_dataset(cfg.input) as dataset:
        rows = find_suspicious_days(dataset)
    rows.to_csv(output_path, index=False, date_format="%Y-%m-%d", mode="x")
    return output_path
