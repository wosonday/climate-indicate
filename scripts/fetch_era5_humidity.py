# /// script
# requires-python = ">=3.12"
# dependencies = ["cdsapi>=0.7.7", "h5netcdf", "h5py", "numpy", "xarray"]
# ///
"""Download hourly ERA5-Land and write daily temperature, humidity, VPD and Heat Index.

Usage: uv run --script scripts/fetch_era5_humidity.py GRID.nc GRID_VARIABLE OUTPUT_FOLDER 1980 2014

GRID.nc is a 0.1 degree lat/lon grid. Only the parts of 1 degree tiles where
GRID_VARIABLE has data are requested. Needs a CDS key in ~/.cdsapirc and the accepted licence
of "reanalysis-era5-land-timeseries". ECMWF asks for sequential requests, so do
not run two copies. Finished tiles are kept: run it again to resume.
"""

import argparse
import tempfile
import zipfile
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple

import numpy as np
import xarray as xr

DATASET = "reanalysis-era5-land-timeseries"
UTC_OFFSET_HOURS = 7
# Raise this number when a formula changes, so that old tiles are not reused.
METHOD = 1
UNITS = {"tas": "degC", "hurs": "%", "vpd": "kPa", "heat_index": "degC"}
# Hourly limits. Tile attributes hold the extremes, and merge_tiles checks them, so
# that one bad tile does not end a download.
LIMITS = {
    "highest_hourly_hurs": (0, 105),
    "highest_hourly_tas": (-90, 60),
    "lowest_hourly_tas": (-90, 60),
}
SOURCE = (
    f"ERA5-Land hourly time series ({DATASET}), Copernicus Climate Data Store, "
    "doi:10.24381/ee82e357, CC-BY 4.0"
)
NOTE = (
    "Local days, UTC+7. tas, hurs and vpd are means of hourly values; hurs and vpd are "
    "calculated from 2 m temperature and dewpoint. heat_index is the daily maximum of "
    "the hourly Heat Index."
)


class Tile(NamedTuple):
    """First and last cell of a tile, in tenths of a degree to avoid rounding trouble."""

    south: int
    north: int
    west: int
    east: int


def calculate_vapour_pressure(kelvin: xr.DataArray) -> xr.DataArray:
    """Saturation vapour pressure over water in kPa, as in the ECMWF model."""
    return 0.61121 * xr.ufuncs.exp(17.502 * (kelvin - 273.16) / (kelvin - 32.19))


def calculate_hourly_heat_index(tas: xr.DataArray, hurs: xr.DataArray) -> xr.DataArray:
    """US National Weather Service heat index in degC."""
    t, r = tas * 1.8 + 32, hurs
    simple = (0.5 * (t + 61 + (t - 68) * 1.2 + r * 0.094) + t) / 2
    regression = (
        -42.379 + 2.04901523 * t + 10.14333127 * r - 0.22475541 * t * r
        - 6.83783e-3 * t**2 - 5.481717e-2 * r**2 + 1.22874e-3 * t**2 * r
        + 8.5282e-4 * t * r**2 - 1.99e-6 * t**2 * r**2
    )
    dry = (13 - r) / 4 * np.sqrt((17 - np.abs(t - 95)).clip(min=0) / 17)
    humid = (r - 85) / 10 * (87 - t) / 5
    regression = regression - dry.where((r < 13) & (t >= 80) & (t <= 112), 0)
    regression = regression + humid.where((r > 85) & (t >= 80) & (t <= 87), 0)
    return (simple.where((simple < 80) | simple.isnull(), regression) - 32) / 1.8


def aggregate_to_days(hourly: xr.Dataset, first_year: int, last_year: int) -> xr.Dataset:
    """Reduce hourly values to local days; a day with a missing hour is NaN.

    tas, hurs and vpd are means. heat_index is the highest hourly value.
    """
    local = hourly.assign_coords(
        time=hourly.time + np.timedelta64(UTC_OFFSET_HOURS, "h")
    ).sel(time=slice(f"{first_year}-01-01T00", f"{last_year}-12-31T23"))
    expected = np.arange(
        f"{first_year}-01-01T00", f"{last_year + 1}-01-01T00", dtype="datetime64[h]"
    )
    if not np.array_equal(local.time.values, expected):
        raise ValueError("hourly record is not complete")
    actual = calculate_vapour_pressure(local.d2m)
    saturated = calculate_vapour_pressure(local.t2m)
    tas = local.t2m - 273.15
    hurs = 100 * actual / saturated
    extremes = {
        "highest_hourly_hurs": float(hurs.max()),
        "highest_hourly_tas": float(tas.max()),
        "lowest_hourly_tas": float(tas.min()),
    }
    hurs = hurs.clip(max=100)
    means = xr.Dataset(
        {"tas": tas, "hurs": hurs, "vpd": (saturated - actual).clip(min=0)}
    )
    days = means.coarsen(time=24).mean(skipna=False)
    heat_index = calculate_hourly_heat_index(tas, hurs)
    days["heat_index"] = heat_index.coarsen(time=24).max(skipna=False)
    days = days.assign_coords(time=expected[::24].astype("datetime64[ns]"))
    for name, units in UNITS.items():
        days[name].attrs["units"] = units
    days.attrs = {**extremes, "method": METHOD}
    return days.astype("float32")


def get_tenths(coordinate: xr.DataArray) -> np.ndarray:
    """Convert degrees to whole tenths and reject cells between ERA5-Land cells."""
    degrees = coordinate.values.astype(float) * 10
    tenths = np.rint(degrees).astype(int)
    if not np.abs(degrees - tenths).max() <= 0.01:
        raise ValueError(f"{coordinate.name} is not on the 0.1 degree ERA5-Land grid")
    if np.unique(tenths).size != tenths.size:
        raise ValueError(f"{coordinate.name} has duplicate cells")
    return tenths


def find_cells_with_data(values: xr.DataArray) -> xr.DataArray:
    """Mark cells with at least one value, reading a few years at a time."""
    for name in ("lat", "lon"):
        if name not in values.coords:
            raise ValueError(f"the grid has no {name!r} coordinate")
        if (np.abs(np.diff(get_tenths(values[name]))) != 1).any():
            raise ValueError(f"{name} must have a cell every 0.1 degree")
    found = xr.zeros_like(values.isel(time=0, drop=True), dtype=bool).load()
    for start in range(0, values.sizes["time"], 1000):
        found |= values.isel(time=slice(start, start + 1000)).notnull().any("time")
    return found.transpose("lat", "lon")


def find_tiles(cells: xr.DataArray) -> list[Tile]:
    """List the smallest boxes that hold the marked cells of each 1 degree square."""
    if not cells.any():
        raise ValueError("the grid variable has no data")
    rows, columns = np.nonzero(cells.transpose("lat", "lon").values)
    lat, lon = get_tenths(cells.lat)[rows], get_tenths(cells.lon)[columns]
    tiles = []
    for corner in sorted(set(zip(lat // 10, lon // 10, strict=True))):
        inside = (lat // 10 == corner[0]) & (lon // 10 == corner[1])
        box_lat, box_lon = lat[inside], lon[inside]
        limits = box_lat.min(), box_lat.max(), box_lon.min(), box_lon.max()
        tiles.append(Tile(*map(int, limits)))
    return tiles


def build_request(tile: Tile, first_year: int, last_year: int) -> dict[str, object]:
    # Half a cell of margin: exact edges lose a row and a column.
    area = [tile.north + 0.5, tile.west - 0.5, tile.south - 0.5, tile.east + 0.5]
    return {
        "variable": ["2m_temperature", "2m_dewpoint_temperature"],
        "area": [round(tenths / 10, 2) for tenths in area],
        "date": [f"{first_year - 1}-12-31/{last_year}-12-31"],
        "data_format": "netcdf",
    }


def check_cells(data: xr.Dataset, tile: Tile) -> None:
    expected = {
        "lat": range(tile.south, tile.north + 1),
        "lon": range(tile.west, tile.east + 1),
    }
    for name, tenths in expected.items():
        if get_tenths(data[name]).tolist() != list(tenths):
            raise ValueError(f"{name} differs from the requested cells of {tile}")


def check_saved_tile(path: Path, tile: Tile, years: tuple[int, int]) -> None:
    """Refuse a tile from an earlier run that does not fit this run."""
    days = np.arange(f"{years[0]}-01-01", f"{years[1] + 1}-01-01", dtype="datetime64[D]")
    with xr.open_dataset(path, engine="h5netcdf") as data:
        check_cells(data, tile)
        same_method = data.attrs.get("method") == METHOD
        same_units = all(data[name].attrs["units"] == UNITS[name] for name in UNITS)
        if not (same_method and same_units and np.array_equal(data.time.values, days)):
            raise ValueError(f"{path} is from another version; delete it to download again")


def read_archive(archive: Path, folder: Path, tile: Tile) -> xr.Dataset:
    """Load the one NetCDF file in a CDS archive and check that no cell is missing."""
    with zipfile.ZipFile(archive) as content:
        names = content.namelist()
        if len(names) != 1:
            raise ValueError(f"expected one file in the archive, found {names}")
        path = folder / "hourly.nc"
        path.write_bytes(content.read(names[0]))
    with xr.open_dataset(path, engine="h5netcdf") as source:
        data = source.load()
    data = data.rename(valid_time="time", latitude="lat", longitude="lon")
    data = data.sortby(["lat", "lon"])
    check_cells(data, tile)
    return data


def fetch_tile(tile: Tile, years: tuple[int, int], target: Path) -> None:
    import cdsapi

    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        archive = folder / "tile.zip"
        cdsapi.Client(quiet=True, progress=False).retrieve(
            DATASET, build_request(tile, *years), str(archive)
        )
        days = aggregate_to_days(read_archive(archive, folder, tile), *years)
    partial = target.with_suffix(".part")
    encoding = {name: {"zlib": True, "complevel": 4} for name in days.data_vars}
    days.to_netcdf(partial, engine="h5netcdf", encoding=encoding)
    partial.replace(target)


def merge_tiles(paths: list[Path], cells: xr.DataArray, target: Path) -> None:
    """Put the tiles on the given grid, keeping only the marked cells."""
    cells = cells.transpose("lat", "lon")
    index = {name: get_tenths(cells[name]).tolist() for name in ("lat", "lon")}
    partial = target.with_suffix(".part")
    partial.unlink(missing_ok=True)
    with ExitStack() as files:
        tiles = [
            files.enter_context(xr.open_dataset(path, engine="h5netcdf"))
            for path in paths
        ]
        for path, tile in zip(paths, tiles, strict=True):
            if not tile.time.equals(tiles[0].time):
                raise ValueError(f"{path.name}: days differ from the first tile")
            if all(np.isnan(tile.attrs[name]) for name in LIMITS):
                print(f"{path.name}: no ERA5-Land data, probably sea")
                continue
            for name, (low, high) in LIMITS.items():
                value = tile.attrs[name]
                if not low <= value <= high:
                    raise ValueError(f"{path.name}: {name} {value:g} not in {low}..{high}")
        # One variable at a time: the whole grid is large.
        for name, units in UNITS.items():
            values = np.full((tiles[0].sizes["time"], *cells.shape), np.nan, "float32")
            for tile in tiles:
                rows = [index["lat"].index(tenth) for tenth in get_tenths(tile.lat)]
                columns = [index["lon"].index(tenth) for tenth in get_tenths(tile.lon)]
                part = tile[name].transpose("time", "lat", "lon").values
                values[:, np.array(rows)[:, None], columns] = part
            values[:, ~cells.values] = np.nan
            data = xr.Dataset(
                {name: (("time", "lat", "lon"), values, {"units": units})},
                coords={"time": tiles[0].time, "lat": cells.lat, "lon": cells.lon},
                attrs={"source": SOURCE, "note": NOTE},
            )
            chunks = tuple(map(min, zip((366, 41, 41), values.shape, strict=True)))
            encoding = {name: {"zlib": True, "complevel": 4, "chunksizes": chunks}}
            data.to_netcdf(partial, mode="a", engine="h5netcdf", encoding=encoding)
    partial.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("variable")
    parser.add_argument("output", type=Path)
    parser.add_argument("first_year", type=int)
    parser.add_argument("last_year", type=int)
    args = parser.parse_args()
    years = (args.first_year, args.last_year)
    if years[0] > years[1]:
        parser.error("first_year is after last_year")
    with xr.open_dataset(args.grid, engine="h5netcdf") as data:
        cells = find_cells_with_data(data[args.variable])
    folder = args.output / f"tiles_{years[0]}_{years[1]}"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    tiles = find_tiles(cells)
    for number, tile in enumerate(tiles, 1):
        path = folder / f"lat{tile.south}-{tile.north}_lon{tile.west}-{tile.east}.nc"
        if not path.exists():
            fetch_tile(tile, years, path)
        check_saved_tile(path, tile, years)
        paths.append(path)
        print(f"{number}/{len(tiles)} {path.name}", flush=True)
    target = args.output / f"era5_land_daily_{years[0]}_{years[1]}.nc"
    merge_tiles(paths, cells, target)
    print(target)


if __name__ == "__main__":
    main()
