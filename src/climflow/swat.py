"""Read daily reach discharge from SWAT 2012 output."""

import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# Fixed Fortran columns of output.rch: (first character, end).
_REACH, _DAY = (5, 10), (19, 25)
_FLOW_COLUMNS = {"FLOW_INcms": (37, 49), "FLOW_OUTcms": (49, 61)}
_HEADER = b"       RCH      GIS   MON     AREAkm2  FLOW_INcms FLOW_OUTcms"
MAX_REACHES = 100_000


def _read_settings(path: Path) -> dict[str, int]:
    """Read the whole-number settings of file.cio by name."""
    text = path.read_text(encoding="latin-1")
    return {
        name: int(value)
        for value, name in re.findall(r"^\s*(\d+)\s*\|\s*(\w+)", text, re.MULTILINE)
    }


def _get_date(year: int, day: int, path: Path) -> pd.Timestamp:
    """Return a date from the day of the year, where 0 means the last day."""
    last = pd.Timestamp(year, 12, 31)
    if day > last.day_of_year:
        raise ValueError(f"{path}: {year} has no day {day}")
    return pd.Timestamp(year, 1, 1) + pd.Timedelta(days=day - 1) if day else last


def _build_time_axis(settings: Mapping[str, int], path: Path) -> pd.DatetimeIndex:
    """Return the printed days, from the first printed year to the end of the run."""
    required = {"NBYR", "IYR", "IDAF", "IDAL", "IPRINT", "NYSKIP", "ICALEN"}
    missing = sorted(required - settings.keys())
    if missing:
        raise ValueError(f"{path}: missing {', '.join(missing)}")
    if settings["IPRINT"] != 1 or settings["ICALEN"] != 0:
        raise ValueError(f"{path}: needs daily output (IPRINT 1) and ICALEN 0")
    skipped = settings["NYSKIP"]
    first_year = settings["IYR"] + skipped
    last_year = settings["IYR"] + settings["NBYR"] - 1
    start = _get_date(first_year, 1 if skipped else max(settings["IDAF"], 1), path)
    end = _get_date(last_year, settings["IDAL"], path)
    if start > end:
        raise ValueError(f"{path}: NYSKIP or IDAF leaves no days to print")
    return pd.date_range(start, end, name="time")


def _map_rows(path: Path) -> np.ndarray:
    """Map output.rch as one row of characters per reach and day."""
    with path.open("rb") as file:
        header = b""
        while b"FLOW_OUTcms" not in header:
            header = file.readline()
            if not header:
                raise ValueError(f"{path}: no FLOW_OUTcms header")
        start = file.tell()
        width = len(file.readline())
    if not header.startswith(_HEADER):
        raise ValueError(f"{path}: columns are not where SWAT 2012 puts them")
    size = path.stat().st_size - start
    if not width or size % width:
        raise ValueError(f"{path}: the file is empty or cut off")
    return np.memmap(path, "S1", "r", offset=start, shape=(size // width, width))


def _parse_column(rows: np.ndarray, column: tuple[int, int], dtype: type) -> np.ndarray:
    start, end = column
    return rows[:, start:end].copy().view(f"S{end - start}").ravel().astype(dtype)


def read_swat_reaches(
    folder: Path, reaches: Mapping[str, int], column: str
) -> xr.DataArray:
    """Read one flow column (m3 s-1) for named reaches of a SWAT run folder.

    output.rch has the day of the year but not the year. The years come from
    file.cio, and every row must agree with that calendar.
    """
    if column not in _FLOW_COLUMNS:
        raise ValueError(f"SWAT column must be one of {', '.join(_FLOW_COLUMNS)}")
    settings_path, path = folder / "file.cio", folder / "output.rch"
    time = _build_time_axis(_read_settings(settings_path), settings_path)
    rows = _map_rows(path)
    # Rows repeat the same list of reaches every day.
    opening = _parse_column(rows[:MAX_REACHES], _REACH, int)
    repeats = np.flatnonzero(opening == opening[0])
    numbers = opening[: repeats[1]] if repeats.size > 1 else opening
    if np.unique(numbers).size != numbers.size:
        raise ValueError(f"{path}: a reach number is repeated within one day")
    if len(rows) != len(time) * numbers.size:
        raise ValueError(
            f"{path}: {len(rows) / numbers.size:g} days, but file.cio gives {len(time)}"
            f" ({time[0]:%Y-%m-%d} to {time[-1]:%Y-%m-%d})"
        )
    if (_parse_column(rows, _REACH, int).reshape(len(time), -1) != numbers).any():
        raise ValueError(f"{path}: the order of the reaches changes")
    days = _parse_column(rows, _DAY, int).reshape(len(time), -1)
    if (days != time.day_of_year.to_numpy()[:, None]).any():
        raise ValueError(f"{path}: days do not match the years in file.cio")
    series = {}
    for name, reach in reaches.items():
        if reach not in numbers:
            raise ValueError(f"{path}: no reach {reach}")
        chosen = rows[numbers.tolist().index(reach) :: numbers.size]
        series[name] = _parse_column(chosen, _FLOW_COLUMNS[column], float)
    return xr.DataArray(
        np.column_stack(list(series.values())),
        dims=("time", "station"),
        coords={"time": time, "station": list(series)},
        attrs={"units": "m3 s-1"},
    )
