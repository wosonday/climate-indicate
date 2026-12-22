"""Read station CSV and gridded NetCDF precipitation as daily datasets."""

from contextlib import ExitStack
from pathlib import Path

import pandas as pd
import xarray as xr

from climflow.config import InputConfig
from climflow.quality import standardize_daily_time, standardize_precipitation


def _read_table(path: Path) -> pd.DataFrame:
    try:  # boundary: parse
        table = pd.read_csv(
            path,
            encoding="utf-8-sig",
            dtype={"id": str, "name": str},
            keep_default_na=False,
            na_values=[""],
        )
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"{path.name}: no days of data") from error
    if table.empty:
        raise ValueError(f"{path.name}: no days of data")
    return table


def _read_station(path: Path, variable: str) -> pd.Series:
    table = _read_table(path)
    try:  # boundary: parse
        dates = pd.DatetimeIndex(pd.to_datetime(table["date"])).normalize()
        values = pd.to_numeric(table[variable])
    except (ValueError, KeyError) as error:
        raise ValueError(f"{path.name}: {error}") from error
    if dates.hasnans:
        raise ValueError(f"{path.name}: missing date")
    duplicates = dates.duplicated()
    if duplicates.any():
        raise ValueError(f"{path.name}: duplicate day {dates[duplicates][0]:%Y-%m-%d}")
    return pd.Series(values.to_numpy(dtype=float), index=dates)


def _read_csv(cfg: InputConfig) -> xr.DataArray:
    if cfg.metadata is None:
        raise ValueError("CSV input requires metadata")
    metadata = _read_table(cfg.metadata)
    ids = metadata["id"]
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError(f"{cfg.metadata.name}: missing or duplicate station ID")
    stations = [_read_station(cfg.path / f"{sid}.csv", cfg.variable) for sid in ids]
    data = pd.concat(stations, axis=1, sort=False)
    coordinates = {
        column: ("station", metadata[column].to_numpy())
        for column in ["name", "lat", "lon"]
    }
    if "elev" in metadata:
        coordinates["elev"] = ("station", metadata["elev"].to_numpy())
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
            if not source.sizes.get("time"):
                raise ValueError(f"{cfg.path.name}: no days of data")
            rain = source[cfg.variable].sortby("time").transpose("time", ...)
            if rain.sizes["time"] > 1 and (rain.time.diff("time").dt.days < 1).any():
                raise ValueError(f"{cfg.path.name}: expected daily precipitation")

        daily = standardize_daily_time(rain)
        result = standardize_precipitation(daily, cfg.units).to_dataset()
        result.set_close(files.pop_all().close)
        return result
