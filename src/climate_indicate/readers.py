"""Read station CSV and gridded NetCDF variables as daily datasets."""

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from os import PathLike
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from climate_indicate.config import InputConfig
from climate_indicate.preparation import (
    arrange_days,
    check_daily_steps,
    check_variable_names,
    is_text,
    prepare,
)
from climate_indicate.quality import check_temperature_order, match_cells


def _read_rows(path: Path, empty_message: str, limit: int | None = None) -> pd.DataFrame:
    """Read a CSV as text and name the file in every error.

    The header is the first row: as a header, pandas would call a second 'rain' 'rain.1'.
    """
    try:  # boundary: parse
        return pd.read_csv(
            path,
            encoding="utf-8-sig",
            header=None,
            dtype=str,
            keep_default_na=False,
            nrows=limit,
        )
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"{path.name}: {empty_message}") from error
    except pd.errors.ParserError as error:
        raise ValueError(f"{path.name}: {error}") from error
    except UnicodeDecodeError as error:
        raise ValueError(f"{path.name}: not UTF-8 text; save it as UTF-8") from error


def _read_table(
    path: Path,
    required: tuple[str, ...],
    empty_message: str,
    optional: tuple[str, ...] = (),
    missing_marks: tuple[str, ...] = ("",),
) -> pd.DataFrame:
    rows = _read_rows(path, empty_message)
    header = pd.Index(rows.iloc[0])
    for column in required:
        if column not in header:
            raise ValueError(f"{path.name}: missing column {column!r}")
    is_read = header.isin(required + optional)
    repeated = header[is_read & header.duplicated()]
    if not repeated.empty:
        raise ValueError(f"{path.name}: more than one column {repeated[0]!r}")
    table = rows.iloc[1:].set_axis(header, axis="columns").loc[:, is_read]
    if table.empty:
        raise ValueError(f"{path.name}: {empty_message}")
    return table.mask(table.isin(missing_marks))


def _read_numeric_column(table: pd.DataFrame, column: str, path: Path) -> pd.Series:
    try:  # boundary: parse
        return pd.to_numeric(table[column])
    except ValueError as error:
        raise ValueError(f"{path.name}: {column}: {error}") from error


def _read_days(path: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    """Read numeric columns by day; empty cells and NA are missing days."""
    if "date" in columns:
        raise ValueError(f"{path.name}: column 'date' holds the days, not values")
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
    check_daily_steps(path.name, dates.sort_values())
    return pd.DataFrame(
        {
            column: _read_numeric_column(table, column, path).to_numpy(dtype=float)
            for column in columns
        },
        index=dates,
    )


def _read_station_columns(path: Path) -> list[str]:
    """Return the station IDs in the header of a CSV file with one column each."""
    columns = _read_rows(path, "no stations", limit=1).iloc[0].to_list()
    if "" in columns or len(set(columns)) < len(columns):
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


def _build_station_dataset(
    data: Mapping[str, pd.DataFrame],
    ids: list[str],
    coordinates: dict[str, tuple[str, np.ndarray]],
) -> xr.Dataset:
    return xr.Dataset(
        {key: (("time", "station"), table.to_numpy()) for key, table in data.items()},
        coords={
            "time": next(iter(data.values())).index.to_numpy(),
            "station": ids,
            **coordinates,
        },
    )


def _read_station_folder(
    folder: Path, metadata: Path, columns: Mapping[str, str]
) -> xr.Dataset:
    """Read one CSV per station; columns maps each variable to its column."""
    ids, coordinates = _read_metadata(metadata)
    names = tuple(columns.values())
    stations = [_read_days(folder / f"{sid}.csv", names) for sid in ids]
    table = pd.concat(stations, axis=1, sort=False)
    data = {key: table[[name]] for key, name in columns.items()}
    return _build_station_dataset(data, ids, coordinates)


def _read_station_columns_file(
    path: Path, metadata: Path | None, key: str
) -> xr.Dataset:
    """Read one variable from a CSV with a column per station."""
    ids = _read_station_columns(path)  # rejects duplicate columns
    coordinates: dict[str, tuple[str, np.ndarray]] = {}
    if metadata is not None:
        columns = ids
        ids, coordinates = _read_metadata(metadata)
        for station in ids:
            if station not in columns:
                raise ValueError(f"{path.name}: no column for station {station!r}")
    return _build_station_dataset(
        {key: _read_days(path, tuple(ids))}, ids, coordinates
    )


def _open_file(path: Path) -> xr.Dataset:
    if not path.is_file():
        raise FileNotFoundError(f"No such file: {path}")
    with path.open("rb") as file:
        # Without an engine xarray prefers the netCDF4 library, which reads wrong
        # values from a cut NetCDF3 file; scipy refuses such a file.
        engine = "scipy" if file.read(3) == b"CDF" else None
    try:  # boundary: parse
        return xr.open_dataset(path, engine=engine, chunks="auto")
    except NotImplementedError:
        # dask cannot split text of any length, which xarray writes in NetCDF3 files.
        return xr.open_dataset(path, engine=engine, chunks={})
    except (LookupError, OSError, ValueError) as error:
        raise ValueError(f"{path.name}: cannot be read as NetCDF: {error}") from error


def _open_netcdf(
    variables: Mapping[str, tuple[Path, str]], files: ExitStack
) -> xr.Dataset:
    """Open the file and name of each variable; files closes them."""
    sources: dict[Path, xr.Dataset] = {}
    result = xr.Dataset()
    for key, (path, name) in variables.items():
        if path not in sources:
            sources[path] = files.enter_context(_open_file(path))
        if name not in sources[path].data_vars:
            raise ValueError(f"{path.name}: missing variable {name!r}")
        da = arrange_days(sources[path][name], f"{path.name}: {key}")
        # Compare observed days before filling gaps, allowing different times of day.
        da = da.assign_coords(time=da.time.dt.floor("D")).rename(key)
        try:  # boundary: parse
            for other in result.values():
                da = match_cells(other, da)
            result = xr.merge([result, da], join="exact", compat="equals")
        except ValueError as error:
            raise ValueError(
                f"{key}: days or cells differ from other variables: {error}"
            ) from error
    return result


def _prepare_all(
    raw: xr.Dataset, units: Mapping[str, str | None], missing: float | Sequence[float]
) -> xr.Dataset:
    """Prepare each variable as if it came from memory."""
    variables = {
        key: prepare(raw[key], key, declared, missing=missing)
        for key, declared in units.items()
    }
    if "tasmax" in variables and "tasmin" in variables:
        check_temperature_order(variables["tasmax"], variables["tasmin"])
    return xr.Dataset(variables)


def _read_grids(
    variables: Mapping[str, tuple[Path, str]],
    units: Mapping[str, str | None],
    missing: float | Sequence[float] = (),
) -> xr.Dataset:
    with ExitStack() as files:
        result = _prepare_all(_open_netcdf(variables, files), units, missing)
        result.set_close(files.pop_all().close)
        return result


def read_dataset(cfg: InputConfig) -> xr.Dataset:
    """Read daily data in canonical units with time first and gaps filled by NaN."""
    units = {key: variable.units for key, variable in cfg.variables.items()}
    if cfg.format == "netcdf":
        sources: dict[str, tuple[Path, str]] = {}
        for key, variable in cfg.variables.items():
            path = variable.path or cfg.path
            if path is None:
                raise ValueError(f"Missing NetCDF path for {key}")
            sources[key] = (path, variable.name)
        return _read_grids(sources, units)
    if cfg.path is None:
        raise ValueError("CSV input requires 'path'")
    if cfg.has_station_columns:
        (key,) = cfg.variables
        raw = _read_station_columns_file(cfg.path, cfg.metadata, key)
    elif cfg.metadata is None:
        raise ValueError("A folder of CSV files requires 'metadata'")
    else:
        columns = {key: variable.name for key, variable in cfg.variables.items()}
        raw = _read_station_folder(cfg.path, cfg.metadata, columns)
    return _prepare_all(raw, units, ())


def _is_name_and_units(value: object) -> bool:
    return isinstance(value, tuple) and len(value) == 2 and all(map(is_text, value))


def read_stations(
    folder: str | PathLike[str],
    stations: str | PathLike[str],
    *,
    missing: float | Sequence[float] = (),
    **variables: tuple[str, str],
) -> xr.Dataset:
    """Read a folder with one CSV per station, named <id>.csv.

    stations is a CSV with columns id, name, lat, lon and optionally elev. Give each
    variable its column and units: pr=("rain", "mm d-1"). The variables are pr,
    tasmax, tasmin, tas, hurs, q, vpd_hourly and heat_index_hourly. missing lists
    codes of missing values, such as -99. Values are converted to the units the index
    functions need and checked.
    """
    check_variable_names(variables)
    for key, value in variables.items():
        if not _is_name_and_units(value):
            raise ValueError(f"{key}: expected (column, units), got {value!r}")
    if not Path(folder).is_dir():
        raise NotADirectoryError(f"folder: no such folder: {folder}")
    columns = {key: column for key, (column, _) in variables.items()}
    raw = _read_station_folder(Path(folder), Path(stations), columns)
    units = {key: declared for key, (_, declared) in variables.items()}
    return _prepare_all(raw, units, missing)


def read_station_table(
    path: str | PathLike[str],
    variable: str,
    units: str,
    stations: str | PathLike[str] | None = None,
    *,
    missing: float | Sequence[float] = (),
) -> xr.Dataset:
    """Read one variable from a CSV with a date column and one column per station.

    variable is a name such as "q" and units its units in the file. stations, a CSV
    as in read_stations, adds coordinates and chooses the stations to read. missing
    lists codes of missing values, such as -99.
    """
    check_variable_names([variable])
    if not is_text(units):
        raise ValueError(f"units: expected text such as 'm3 s-1', got {units!r}")
    if not Path(path).is_file():
        raise FileNotFoundError(f"path: no such file: {path}")
    metadata = None if stations is None else Path(stations)
    raw = _read_station_columns_file(Path(path), metadata, variable)
    return _prepare_all(raw, {variable: units}, missing)


def read_netcdf(
    path: str | PathLike[str] | Mapping[str, str | PathLike[str]],
    *,
    missing: float | Sequence[float] = (),
    **variables: str | tuple[str, str],
) -> xr.Dataset:
    """Open daily NetCDF variables on one grid, from one file or one file each.

    Give each variable its name in the file, tasmax="tx", or name and units,
    tasmax=("tx", "K"), when the file has no units. For one file each, path maps the
    same variables to files. The variables and missing are those of read_stations.
    Values stay on disk until computed: use the result in a with block, or load() and
    close() it.
    """
    check_variable_names(variables)
    names: dict[str, str] = {}
    units: dict[str, str | None] = {}
    for key, value in variables.items():
        if isinstance(value, str) and value.strip():
            names[key], units[key] = value, None
        elif _is_name_and_units(value):
            names[key], units[key] = value
        else:
            raise ValueError(f"{key}: expected a name or (name, units), got {value!r}")
    if isinstance(path, Mapping):
        if set(path) != set(names):
            raise ValueError(
                f"path has files for {sorted(path)}, but the variables are "
                f"{sorted(names)}"
            )
        paths = {key: Path(file) for key, file in path.items()}
    else:
        paths = dict.fromkeys(names, Path(path))
    return _read_grids({key: (paths[key], names[key]) for key in names}, units, missing)
