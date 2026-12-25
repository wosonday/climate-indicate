"""Read files of stations and grids as daily datasets."""

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from climate_indicate.config import InputConfig
from climate_indicate.preparation import (
    arrange_days,
    calculate_day_steps,
    check_daily_steps,
    check_variable_names,
    is_text,
    prepare,
)
from climate_indicate.quality import (
    DATE_INDEXES,
    DEGREES,
    check_temperature_order,
    match_cells,
)

# Attributes with which xarray turns a stored number into a value.
_PACKING = ("_FillValue", "missing_value", "scale_factor", "add_offset", "_Unsigned")


def _read_csv(path: Path, empty_message: str) -> pd.DataFrame:
    """Read a CSV as text and name the file in every error.

    The header is the first row: as a header, pandas would call a second 'rain' 'rain.1'.
    """
    try:  # boundary: parse
        rows = pd.read_csv(
            path, encoding="utf-8-sig", header=None, dtype=str, keep_default_na=False
        )
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"{path.name}: {empty_message}") from error
    except pd.errors.ParserError as error:
        raise ValueError(f"{path.name}: {error}") from error
    except UnicodeDecodeError as error:
        raise ValueError(f"{path.name}: not UTF-8 text; save it as UTF-8") from error
    return rows.iloc[1:].set_axis(pd.Index(rows.iloc[0]), axis="columns")


def _read_parquet(path: Path) -> pd.DataFrame:
    """Read a Parquet file; days saved as the index become the column 'date'."""
    try:  # boundary: parse
        table = pd.read_parquet(path, engine="pyarrow")
    except ValueError as error:
        raise ValueError(f"{path.name}: cannot be read as Parquet: {error}") from error
    if table.columns.nlevels > 1:
        raise ValueError(f"{path.name}: {table.columns.nlevels} levels of columns")
    if "date" not in table.columns and not isinstance(table.index, pd.RangeIndex):
        table = table.reset_index(names="date")
    return table.set_axis(table.columns.astype(str), axis="columns")


def _read_file(path: Path, empty_message: str) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return _read_parquet(path)
    return _read_csv(path, empty_message)


def _select_columns(
    table: pd.DataFrame,
    path: Path,
    required: tuple[str, ...],
    empty_message: str,
    optional: tuple[str, ...] = (),
) -> pd.DataFrame:
    header = table.columns
    for column in required:
        if column not in header:
            raise ValueError(f"{path.name}: missing column {column!r}")
    is_read = header.isin(required + optional)
    repeated = header[is_read & header.duplicated()]
    if not repeated.empty:
        raise ValueError(f"{path.name}: more than one column {repeated[0]!r}")
    table = table.loc[:, is_read]
    if table.empty:
        raise ValueError(f"{path.name}: {empty_message}")
    return table


def _read_numeric_column(table: pd.DataFrame, column: str, path: Path) -> np.ndarray:
    """Return decimals; empty cells and NA are missing values."""
    values = table[column]
    if values.dtype.kind not in "iuf":
        values = values.astype(object)  # Parquet has many types for the same values
    kind = pd.api.types.infer_dtype(values)
    if kind == "string":
        values = values.mask(values.isin(("", "NA")))
    elif kind not in ("integer", "floating", "decimal", "empty"):
        raise ValueError(f"{path.name}: {column}: {kind} values, not numbers")
    try:  # boundary: parse
        return pd.to_numeric(values).to_numpy(dtype=float)
    except ValueError as error:
        raise ValueError(f"{path.name}: {column}: {error}") from error


def _parse_dates(column: pd.Series, path: Path) -> pd.DatetimeIndex:
    """Parse days written as text or numbers, or take the dates of a Parquet file."""
    message = f"{path.name}: dates must be YYYY-MM-DD or YYYYMMDD"
    if column.dtype.kind == "M":
        dates = pd.DatetimeIndex(column)
        if dates.tz is not None or dates.hasnans:
            raise ValueError(message)
        return dates
    text = column.astype(str)
    pattern = r"[0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]{8}"
    if not text.str.fullmatch(pattern, na=False).all():
        raise ValueError(message)
    parsed = pd.to_datetime(text, format="ISO8601", errors="coerce")
    if parsed.isna().any():
        raise ValueError(message)
    return pd.DatetimeIndex(parsed)


def _parse_days(
    table: pd.DataFrame, columns: tuple[str, ...], path: Path
) -> pd.DataFrame:
    """Return numeric columns by day."""
    if "date" in columns:
        raise ValueError(f"{path.name}: column 'date' holds the days, not values")
    table = _select_columns(table, path, ("date", *columns), "no days of data")
    dates = _parse_dates(table["date"], path)
    check_daily_steps(path.name, dates.sort_values())
    values = {column: _read_numeric_column(table, column, path) for column in columns}
    return pd.DataFrame(values, index=dates.floor("D"))


def _read_metadata(path: Path) -> tuple[list[str], dict[str, tuple[str, np.ndarray]]]:
    """Return station IDs and their coordinates."""
    metadata = _select_columns(
        _read_file(path, "no stations"),
        path,
        ("id", "name", "lat", "lon"),
        "no stations",
        optional=("elev",),
    )
    text = metadata[["id", "name"]]
    text = text.astype(str).mask(text.isna(), "")  # pandas 2 writes "None"
    ids = text["id"]
    if (ids == "").any() or ids.duplicated().any():
        raise ValueError(f"{path.name}: missing or duplicate station ID")
    coordinates = {"name": ("station", text["name"].to_numpy())}
    for column in ("lat", "lon", "elev"):
        if column in metadata:
            values = _read_numeric_column(metadata, column, path)
            if column != "elev" and np.isnan(values).any():
                raise ValueError(f"{path.name}: missing {column}")
            coordinates[column] = ("station", values)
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


def _find_station_file(folder: Path, station: str) -> Path:
    paths = [folder / f"{station}{suffix}" for suffix in (".csv", ".parquet")]
    found = [path for path in paths if path.is_file()]
    if not found:
        raise FileNotFoundError(f"{folder}: no {paths[0].name} or {paths[1].name}")
    if len(found) > 1:
        raise ValueError(f"{folder}: both {paths[0].name} and {paths[1].name}; keep one")
    return found[0]


def _read_station_folder(
    folder: Path, metadata: Path, columns: Mapping[str, str]
) -> xr.Dataset:
    """Read one file per station; columns maps each variable to its column."""
    ids, coordinates = _read_metadata(metadata)
    names = tuple(columns.values())
    paths = [_find_station_file(folder, station) for station in ids]
    stations = [
        _parse_days(_read_file(path, "no days of data"), names, path) for path in paths
    ]
    # Every day, because stations can miss different days.
    table = pd.concat(stations, axis=1, sort=False).asfreq("D")
    data = {key: table[[name]] for key, name in columns.items()}
    return _build_station_dataset(data, ids, coordinates)


def _read_station_columns_file(
    path: Path, metadata: Path | None, key: str
) -> xr.Dataset:
    """Read one variable from a file with a column per station."""
    table = _read_file(path, "no stations")
    ids = [column for column in table.columns if column != "date"]
    if "" in ids or not table.columns.is_unique:
        raise ValueError(f"{path.name}: missing or duplicate station ID")
    if not ids:
        raise ValueError(f"{path.name}: no stations")
    coordinates: dict[str, tuple[str, np.ndarray]] = {}
    if metadata is not None:
        columns = ids
        ids, coordinates = _read_metadata(metadata)
        for station in ids:
            if station not in columns:
                raise ValueError(f"{path.name}: no column for station {station!r}")
    return _build_station_dataset(
        {key: _parse_days(table, tuple(ids), path)}, ids, coordinates
    )


def _open_lazily(path: Path, kind: str, **options: Any) -> xr.Dataset:
    """Open a source of values that are read when computed."""
    try:  # boundary: parse
        return xr.open_dataset(path, chunks="auto", **options)
    except NotImplementedError:
        # dask cannot split text of any length, which xarray writes in NetCDF3 files.
        return xr.open_dataset(path, chunks={}, **options)
    except (LookupError, OSError, ValueError) as error:
        raise ValueError(f"{path.name}: cannot be read as {kind}: {error}") from error


def _open_netcdf(path: Path) -> xr.Dataset:
    if path.is_dir():
        raise IsADirectoryError(f"{path} is a folder; read_zarr reads Zarr stores")
    if not path.is_file():
        raise FileNotFoundError(f"No such file: {path}")
    with path.open("rb") as file:
        # Without an engine xarray prefers the netCDF4 library, which reads wrong
        # values from a cut NetCDF3 file; scipy refuses such a file.
        engine = "scipy" if file.read(3) == b"CDF" else None
    return _open_lazily(path, "NetCDF", engine=engine)


def _open_zarr(path: Path) -> xr.Dataset:
    if not path.is_dir():
        raise FileNotFoundError(f"No such Zarr store: {path}")
    # A copy of all metadata in one file can be old, and saves no time on a disk.
    return _open_lazily(path, "Zarr", engine="zarr", consolidated=False)


def _open_parts(store: Path, name: object) -> tuple[Any, int, int]:
    """Open an array of a store and count its files: the absent ones, and all."""
    import zarr  # optional; xarray has opened the store with it

    array = zarr.open_array(store / str(name), mode="r")
    total, stored = array.nchunks, array.nchunks_initialized
    if array.shards is not None:  # one file holds several chunks
        sizes = zip(array.shape, array.shards, strict=True)
        total = math.prod(math.ceil(size / length) for size, length in sizes)
        stored //= math.prod(array.shards) // math.prod(array.chunks)
    return array, total - stored, total


def _warn_about_parts(message: str, value: str) -> None:
    warnings.warn(
        f"{message} and read as {value}; if the store was copied, compare it with the "
        "original",
        skip_file_prefixes=(str(Path(__file__).parent),),
    )


def _check_axis_parts(da: xr.DataArray, store: Path) -> None:
    """Refuse days and positions that lack parts: values would be at wrong places.

    Most often Zarr reads an absent part as 0, and writers leave out a part that holds
    only 0. So an axis can be complete without the file of its 0, which fits the usual
    step then. If it does not fit, it can also be a number that was lost.
    """
    for name, coordinate in da.coords.items():
        if name not in da.dims and (name not in DEGREES or not coordinate.ndim):
            continue
        axis, absent, total = _open_parts(store, name)
        if not absent:
            continue
        message = f"{store.name}: {absent} of {total} parts of {name!r} are absent"
        if axis.fill_value or axis.dtype.kind not in "iuf":
            raise ValueError(message)  # it is not read as 0
        numbers = axis[:].astype(float).ravel()
        steps = np.diff(numbers)
        if not ((steps > 0).all() or (steps < 0).all()):
            raise ValueError(message)
        index = da.indexes.get(name)
        if isinstance(index, DATE_INDEXES):  # the hour does not count
            steps = calculate_day_steps(index.floor("D")).to_numpy()
        zero = np.flatnonzero(numbers == 0)[0]
        beside = steps[max(zero - 1, 0) : zero + 1]
        if len(beside) and not np.allclose(beside, np.median(steps), rtol=1e-3):
            _warn_about_parts(message, str(coordinate.values.ravel()[zero])[:10])


def _warn_about_absent_values(da: xr.DataArray, store: Path) -> None:
    """Warn when Zarr gives a number, not NaN, for a part that is not on disk.

    This is no error, because writers leave out the parts that hold only that number.
    """
    array, absent, total = _open_parts(store, da.name)
    if not absent:
        return
    packing = {key: da.encoding[key] for key in _PACKING if key in da.encoding}
    stored = xr.Dataset({"fill": ((), array.fill_value or 0, packing)})
    value = float(xr.decode_cf(stored)["fill"])
    if not np.isnan(value):
        message = f"{store.name}: {absent} of {total} parts of {da.name!r} are absent"
        _warn_about_parts(message, f"{value:g}")


def _select_variables(
    variables: Mapping[str, tuple[Path, str]],
    open_source: Callable[[Path], xr.Dataset],
    files: ExitStack,
) -> xr.Dataset:
    """Open the source and name of each variable; files closes them."""
    sources: dict[Path, xr.Dataset] = {}
    result = xr.Dataset()
    for key, (path, name) in variables.items():
        if path not in sources:
            sources[path] = files.enter_context(open_source(path))
        if name not in sources[path].data_vars:
            found = ", ".join(map(str, sources[path].data_vars)) or "no variables"
            raise ValueError(f"{path.name}: missing variable {name!r}; it has {found}")
        if path.is_dir():
            _check_axis_parts(sources[path][name], path)
            _warn_about_absent_values(sources[path][name], path)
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
    open_source: Callable[[Path], xr.Dataset] = _open_netcdf,
) -> xr.Dataset:
    with ExitStack() as files:
        raw = _select_variables(variables, open_source, files)
        result = _prepare_all(raw, units, missing)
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
    """Read a folder with one file per station, named <id>.csv or <id>.parquet.

    stations is a file of either kind with columns id, name, lat, lon and optionally
    elev. Give each variable its column and units: pr=("rain", "mm d-1"). The
    variables are pr, tasmax, tasmin, tas, hurs, q, vpd_hourly and heat_index_hourly.
    missing lists codes of missing values, such as -99. Values are converted to the
    units the index functions need and checked.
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
    """Read one variable from a CSV or Parquet file with a column per station.

    The days are in a column date, or in the index of a pandas table saved as Parquet.
    variable is a name such as "q" and units its units in the file. stations, a list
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


type _Paths = str | PathLike[str] | Mapping[str, str | PathLike[str]]


def _read_named_grids(
    path: _Paths,
    variables: Mapping[str, str | tuple[str, str]],
    missing: float | Sequence[float],
    open_source: Callable[[Path], xr.Dataset],
) -> xr.Dataset:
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
    sources = {key: (paths[key], names[key]) for key in names}
    return _read_grids(sources, units, missing, open_source)


def read_netcdf(
    path: _Paths,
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
    return _read_named_grids(path, variables, missing, _open_netcdf)


def read_zarr(
    path: _Paths,
    *,
    missing: float | Sequence[float] = (),
    **variables: str | tuple[str, str],
) -> xr.Dataset:
    """Open daily variables of Zarr stores, folders on disk, as read_netcdf does.

    A store can lack files, for example after a copy that was cut off. Without days or
    positions this is an error. Absent values are read as NaN, or as a number such as
    0, which gives a warning.
    """
    return _read_named_grids(path, variables, missing, _open_zarr)
