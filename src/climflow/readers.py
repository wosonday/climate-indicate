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


def _check_duplicate_days(path: Path, dates: pd.Index) -> None:
    duplicates = dates.duplicated()
    if duplicates.any():
        raise ValueError(f"{path.name}: duplicate day {dates[duplicates][0]:%Y-%m-%d}")


def _read_station(path: Path, variable: str) -> pd.Series:
    table = _read_table(path, ("date", variable), "no days of data")
    try:  # boundary: parse
        dates = pd.DatetimeIndex(
            pd.to_datetime(table["date"], format="ISO8601")
        ).normalize()
    except ValueError as error:
        raise ValueError(f"{path.name}: dates must be YYYY-MM-DD") from error
    if dates.hasnans:
        raise ValueError(f"{path.name}: missing date")
    _check_duplicate_days(path, dates)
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
            if not source.sizes.get("time"):
                raise ValueError(f"{cfg.path.name}: no days of data")
            rain = source[cfg.variable].sortby("time").transpose("time", ...)
            _check_duplicate_days(cfg.path, rain.indexes["time"])
            if rain.sizes["time"] > 1 and (rain.time.diff("time").dt.days < 1).any():
                raise ValueError(f"{cfg.path.name}: expected daily precipitation")

        daily = standardize_daily_time(rain)
        result = standardize_precipitation(daily, cfg.units).to_dataset()
        result.set_close(files.pop_all().close)
        return result
