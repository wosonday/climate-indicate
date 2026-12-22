"""Read station CSV and gridded NetCDF precipitation as daily datasets."""

from contextlib import ExitStack
from pathlib import Path

import pandas as pd
import xarray as xr

from climflow.config import InputConfig
from climflow.quality import standardize_daily_time, standardize_precipitation


def _read_table(
    path: Path, required: tuple[str, ...], empty_message: str
) -> pd.DataFrame:
    try:  # boundary: parse
        table = pd.read_csv(
            path,
            encoding="utf-8-sig",
            dtype={"id": str, "name": str, "date": str},
            keep_default_na=False,
            na_values=[""],
        )
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"{path.name}: {empty_message}") from error
    if table.empty:
        raise ValueError(f"{path.name}: {empty_message}")
    for column in required:
        if column not in table:
            raise ValueError(f"{path.name}: missing column {column!r}")
    return table


def _read_numeric_column(table: pd.DataFrame, column: str, path: Path) -> pd.Series:
    try:  # boundary: parse
        return pd.to_numeric(table[column])
    except ValueError as error:
        raise ValueError(f"{path.name}: {column}: {error}") from error


def _check_daily_steps(path: Path, dates: pd.Index) -> None:
    duplicates = dates.duplicated()
    if duplicates.any():
        raise ValueError(f"{path.name}: duplicate day {dates[duplicates][0]:%Y-%m-%d}")
    if len(dates) > 1:
        steps = pd.TimedeltaIndex(dates[1:] - dates[:-1])
        seconds = pd.Series(steps.total_seconds())
        if seconds.min() < 86400 or seconds.median() > 86400:
            raise ValueError(f"{path.name}: expected daily precipitation")


def _read_station(path: Path, variable: str) -> pd.Series:
    table = _read_table(path, ("date", variable), "no days of data")
    message = f"{path.name}: dates must be YYYY-MM-DD or YYYYMMDD"
    pattern = r"[0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]{8}"
    if not table["date"].str.fullmatch(pattern, na=False).all():
        raise ValueError(message)
    try:  # boundary: parse
        dates = pd.DatetimeIndex(pd.to_datetime(table["date"], format="ISO8601"))
    except ValueError as error:
        raise ValueError(message) from error
    _check_daily_steps(path, dates.sort_values())
    values = _read_numeric_column(table, variable, path)
    return pd.Series(values.to_numpy(dtype=float), index=dates)


def _read_csv(cfg: InputConfig) -> xr.DataArray:
    if cfg.metadata is None:
        raise ValueError("CSV input requires metadata")
    metadata = _read_table(cfg.metadata, ("id", "name", "lat", "lon"), "no stations")
    ids = metadata["id"]
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError(f"{cfg.metadata.name}: missing or duplicate station ID")
    coordinates = {"name": ("station", metadata["name"].to_numpy())}
    for column in ("lat", "lon", "elev"):
        if column in metadata:
            values = _read_numeric_column(metadata, column, cfg.metadata)
            if column != "elev" and values.isna().any():
                raise ValueError(f"{cfg.metadata.name}: missing {column}")
            coordinates[column] = ("station", values.to_numpy())
    stations = [_read_station(cfg.path / f"{sid}.csv", cfg.variable) for sid in ids]
    data = pd.concat(stations, axis=1, sort=False)
    return xr.DataArray(
        data.to_numpy(),
        dims=("time", "station"),
        coords={
            "time": data.index.to_numpy(),
            "station": ids.to_numpy(),
            **coordinates,
        },
    )


def read_dataset(cfg: InputConfig) -> xr.Dataset:
    """Read daily precipitation in mm d-1 with time first and gaps filled by NaN."""
    with ExitStack() as files:
        if cfg.format == "csv":
            rain = _read_csv(cfg)
        else:
            source = files.enter_context(
                xr.open_dataset(cfg.path, chunks="auto", engine="h5netcdf")
            )
            if cfg.variable not in source.data_vars:
                raise ValueError(f"{cfg.path.name}: missing variable {cfg.variable!r}")
            rain = source[cfg.variable]
            if "time" not in rain.dims:
                raise ValueError(
                    f"{cfg.path.name}: {cfg.variable!r} has no time dimension"
                )
            if not rain.sizes["time"]:
                raise ValueError(f"{cfg.path.name}: no days of data")
            rain = rain.sortby("time").transpose("time", ...)
            _check_daily_steps(cfg.path, rain.indexes["time"])

        daily = standardize_daily_time(rain)
        result = standardize_precipitation(daily, cfg.units).to_dataset()
        result.set_close(files.pop_all().close)
        return result
