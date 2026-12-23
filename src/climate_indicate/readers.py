"""Read station CSV and gridded NetCDF variables as daily datasets."""

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from climate_indicate.config import HOURLY_VARIABLES, InputConfig
from climate_indicate.quality import (
    check_temperature_order,
    rename_cell_coordinates,
    standardize_daily_time,
    standardize_discharge,
    standardize_hourly_summary,
    standardize_humidity,
    standardize_precipitation,
    standardize_temperature,
)


def _read_table(
    path: Path,
    required: tuple[str, ...],
    empty_message: str,
    optional: tuple[str, ...] = (),
    missing_marks: tuple[str, ...] = ("",),
) -> pd.DataFrame:
    try:  # boundary: parse
        table = pd.read_csv(
            path,
            encoding="utf-8-sig",
            dtype=str,
            keep_default_na=False,
            na_values=list(missing_marks),
        )
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"{path.name}: {empty_message}") from error
    except pd.errors.ParserError as error:
        raise ValueError(f"{path.name}: {error}") from error
    # pandas takes the first column as an index when every row has an extra field.
    if not isinstance(table.index, pd.RangeIndex):
        raise ValueError(f"{path.name}: rows have more fields than the header")
    if table.empty:
        raise ValueError(f"{path.name}: {empty_message}")
    for column in required:
        if column not in table:
            raise ValueError(f"{path.name}: missing column {column!r}")
    return table[[c for c in table.columns if c in required + optional]]


def _read_numeric_column(table: pd.DataFrame, column: str, path: Path) -> pd.Series:
    try:  # boundary: parse
        return pd.to_numeric(table[column])
    except ValueError as error:
        raise ValueError(f"{path.name}: {column}: {error}") from error


def _check_daily_steps(source: str, dates: pd.Index) -> None:
    duplicates = dates.duplicated()
    if duplicates.any():
        raise ValueError(f"{source}: duplicate day {dates[duplicates][0]:%Y-%m-%d}")
    if len(dates) > 1:
        steps = pd.TimedeltaIndex(dates[1:] - dates[:-1])
        seconds = pd.Series(steps.total_seconds())
        if seconds.min() < 86400 or seconds.median() > 86400:
            raise ValueError(f"{source}: expected daily data")


def _read_days(path: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    """Read numeric columns by day; empty cells and NA are missing days."""
    table = _read_table(
        path, ("date", *columns), "no days of data", missing_marks=("", "NA")
    )
    message = f"{path.name}: dates must be YYYY-MM-DD or YYYYMMDD"
    pattern = r"[0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]{8}"
    if not table["date"].str.fullmatch(pattern, na=False).all():
        raise ValueError(message)
    parsed = pd.to_datetime(table["date"], format="ISO8601", errors="coerce")
    if parsed.isna().any():
        raise ValueError(message)
    dates = pd.DatetimeIndex(parsed)
    _check_daily_steps(path.name, dates.sort_values())
    return pd.DataFrame(
        {
            column: _read_numeric_column(table, column, path).to_numpy(dtype=float)
            for column in columns
        },
        index=dates,
    )


def _read_station_columns(path: Path) -> list[str]:
    """Return the station IDs in the header of a CSV file with one column each."""
    header = pd.read_csv(
        path,
        header=None,
        nrows=1,
        dtype=str,
        encoding="utf-8-sig",
        keep_default_na=False,
    )
    columns = header.iloc[0]
    if (columns == "").any() or columns.duplicated().any():
        raise ValueError(f"{path.name}: missing or duplicate station ID")
    stations = [column for column in columns if column != "date"]
    if not stations:
        raise ValueError(f"{path.name}: no stations")
    return stations


def _read_metadata(path: Path) -> tuple[list[str], dict[str, tuple[str, np.ndarray]]]:
    """Return station IDs and their coordinates."""
    metadata = _read_table(
        path, ("id", "name", "lat", "lon"), "no stations", optional=("elev",)
    )
    ids = metadata["id"]
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError(f"{path.name}: missing or duplicate station ID")
    coordinates = {"name": ("station", metadata["name"].to_numpy())}
    for column in ("lat", "lon", "elev"):
        if column in metadata:
            values = _read_numeric_column(metadata, column, path)
            if column != "elev" and values.isna().any():
                raise ValueError(f"{path.name}: missing {column}")
            coordinates[column] = ("station", values.to_numpy())
    return ids.to_list(), coordinates


def _read_csv(cfg: InputConfig) -> xr.Dataset:
    if cfg.path is None:
        raise ValueError("CSV input requires 'path'")
    coordinates: dict[str, tuple[str, np.ndarray]] = {}
    if cfg.metadata is not None:
        ids, coordinates = _read_metadata(cfg.metadata)
    else:
        ids = _read_station_columns(cfg.path)
    if cfg.has_station_columns:
        _read_station_columns(cfg.path)  # rejects duplicate columns
        (key,) = cfg.variables
        data = {key: _read_days(cfg.path, tuple(ids))}
    else:
        names = tuple(variable.name for variable in cfg.variables.values())
        stations = [_read_days(cfg.path / f"{sid}.csv", names) for sid in ids]
        table = pd.concat(stations, axis=1, sort=False)
        data = {key: table[[v.name]] for key, v in cfg.variables.items()}
    return xr.Dataset(
        {key: (("time", "station"), table.to_numpy()) for key, table in data.items()},
        coords={
            "time": next(iter(data.values())).index.to_numpy(),
            "station": ids,
            **coordinates,
        },
    )


def _read_netcdf(cfg: InputConfig, files: ExitStack) -> xr.Dataset:
    sources: dict[Path, xr.Dataset] = {}
    result = xr.Dataset()
    for key, variable in cfg.variables.items():
        path = variable.path or cfg.path
        if path is None:
            raise ValueError(f"Missing NetCDF path for {key}")
        if path not in sources:
            sources[path] = files.enter_context(
                xr.open_dataset(path, chunks="auto", engine="h5netcdf")
            )
        source = sources[path]
        if variable.name not in source.data_vars:
            raise ValueError(f"{path.name}: missing variable {variable.name!r}")
        da = rename_cell_coordinates(source[variable.name])
        if "time" not in da.dims:
            raise ValueError(f"{path.name}: {variable.name!r} has no time dimension")
        if not da.sizes["time"]:
            raise ValueError(f"{path.name}: no days of data")
        da = da.sortby("time").transpose("time", ...)
        _check_daily_steps(f"{path.name}: {key}", da.indexes["time"])
        # Compare observed days before filling gaps, allowing different times of day.
        da = da.assign_coords(time=da.time.dt.floor("D")).rename(key)
        if result.data_vars and (
            set(result.dims) != set(da.dims) or set(result.indexes) != set(da.indexes)
        ):
            raise ValueError(f"{key}: grid dimensions differ from other variables")
        try:  # boundary: parse
            result = xr.merge([result, da], join="exact", compat="equals")
        except (xr.AlignmentError, xr.MergeError) as error:
            raise ValueError(
                f"{key}: days or cells differ from other variables"
            ) from error
    return result


def read_dataset(cfg: InputConfig) -> xr.Dataset:
    """Read daily data in canonical units with time first and gaps filled by NaN."""
    with ExitStack() as files:
        raw = _read_csv(cfg) if cfg.format == "csv" else _read_netcdf(cfg, files)
        variables: dict[str, xr.DataArray] = {}
        for key, variable in cfg.variables.items():
            daily = standardize_daily_time(raw[key])
            if key == "pr":
                variables[key] = standardize_precipitation(daily, variable.units)
            elif key == "q":
                variables[key] = standardize_discharge(daily, variable.units)
            elif key == "hurs":
                variables[key] = standardize_humidity(daily, variable.units)
            elif key in HOURLY_VARIABLES.values():
                variables[key] = standardize_hourly_summary(daily, key, variable.units)
            else:
                variables[key] = standardize_temperature(daily, key, variable.units)
        if "tasmax" in variables and "tasmin" in variables:
            check_temperature_order(variables["tasmax"], variables["tasmin"])
        result = xr.Dataset(variables)
        result.set_close(files.pop_all().close)
        return result
