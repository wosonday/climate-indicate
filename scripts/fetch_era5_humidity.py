# /// script
# requires-python = ">=3.12"
# dependencies = ["cdsapi>=0.7.7", "h5netcdf", "h5py", "numpy", "xarray"]
# ///
"""Download hourly ERA5-Land and write daily temperature, humidity, VPD and Heat Index.

Usage: uv run --script scripts/fetch_era5_humidity.py GRID.nc GRID_VARIABLE OUTPUT_FOLDER 1980 2014

GRID.nc is a 0.1 degree lat/lon grid; only 1 degree tiles where GRID_VARIABLE
has data are requested. Needs a CDS key in ~/.cdsapirc and the accepted licence
of "reanalysis-era5-land-timeseries". ECMWF asks for sequential requests, so do
not run two copies. Finished tiles are kept: run it again to resume.
"""

import argparse
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import xarray as xr

DATASET = "reanalysis-era5-land-timeseries"
UTC_OFFSET_HOURS = 7
UNITS = {"tas": "degC", "hurs": "%", "vpd": "kPa", "heat_index": "degC"}
Tile = tuple[int, int]


def calculate_vapour_pressure(kelvin: xr.DataArray) -> xr.DataArray:
    """Saturation vapour pressure over water in kPa, as in the ECMWF model."""
    return 0.61121 * np.exp(17.502 * (kelvin - 273.16) / (kelvin - 32.19))


def calculate_hourly_heat_index(tas: xr.DataArray, hurs: xr.DataArray) -> xr.DataArray:
    """US National Weather Service heat index in degC, without its two small adjustments."""
    t, r = tas * 1.8 + 32, hurs
    simple = (0.5 * (t + 61 + (t - 68) * 1.2 + r * 0.094) + t) / 2
    regression = (
        -42.379 + 2.04901523 * t + 10.14333127 * r - 0.22475541 * t * r
        - 6.83783e-3 * t**2 - 5.481717e-2 * r**2 + 1.22874e-3 * t**2 * r
        + 8.5282e-4 * t * r**2 - 1.99e-6 * t**2 * r**2
    )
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
    hurs = (100 * actual / saturated).clip(max=100)
    means = xr.Dataset(
        {"tas": tas, "hurs": hurs, "vpd": (saturated - actual).clip(min=0)}
    )
    days = means.coarsen(time=24).mean(skipna=False)
    heat_index = calculate_hourly_heat_index(tas, hurs)
    days["heat_index"] = heat_index.coarsen(time=24).max(skipna=False)
    days = days.assign_coords(time=expected[::24].astype("datetime64[ns]"))
    for name, units in UNITS.items():
        days[name].attrs["units"] = units
    return days.astype("float32")


def find_tiles(cells: xr.DataArray) -> list[Tile]:
    """List the south-west corners of the 1 degree tiles that hold data."""
    points = cells.where(cells.notnull()).stack(cell=("lat", "lon")).dropna("cell")
    # Tenths of a degree avoid rounding trouble at tile edges.
    corners = zip(
        np.rint(points.lat.values * 10).astype(int) // 10,
        np.rint(points.lon.values * 10).astype(int) // 10,
        strict=True,
    )
    return sorted({(int(lat), int(lon)) for lat, lon in corners})


def build_request(tile: Tile, first_year: int, last_year: int) -> dict[str, object]:
    south, west = tile
    return {
        "variable": ["2m_temperature", "2m_dewpoint_temperature"],
        # Half a cell of margin: exact edges lose a row and a column.
        "area": [south + 0.95, west - 0.05, south - 0.05, west + 0.95],
        "date": [f"{first_year - 1}-12-31/{last_year}-12-31"],
        "data_format": "netcdf",
    }


def open_archive(archive: Path, folder: Path) -> xr.Dataset:
    """Open the one NetCDF file in a CDS archive and check that it is a full tile."""
    with zipfile.ZipFile(archive) as content:
        names = content.namelist()
        if len(names) != 1:
            raise ValueError(f"expected one file in the archive, found {names}")
        path = folder / "hourly.nc"
        path.write_bytes(content.read(names[0]))
    data = xr.open_dataset(path, engine="h5netcdf").rename(
        valid_time="time", latitude="lat", longitude="lon"
    )
    if (data.sizes["lat"], data.sizes["lon"]) != (10, 10):
        raise ValueError(f"expected 10 x 10 cells, found {dict(data.sizes)}")
    return data


def fetch_tile(tile: Tile, years: tuple[int, int], target: Path) -> None:
    import cdsapi

    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        archive = folder / "tile.zip"
        cdsapi.Client(quiet=True, progress=False).retrieve(
            DATASET, build_request(tile, *years), str(archive)
        )
        with open_archive(archive, folder) as hourly:
            days = aggregate_to_days(hourly.load(), *years)
    partial = target.with_suffix(".part")
    encoding = {name: {"zlib": True, "complevel": 4} for name in days.data_vars}
    days.to_netcdf(partial, engine="h5netcdf", encoding=encoding)
    partial.replace(target)


def merge_tiles(paths: list[Path], cells: xr.DataArray, target: Path) -> None:
    """Put the tiles on the given grid, keeping only cells where it has data."""
    grid = cells.notnull()
    index = {name: np.rint(grid[name].values * 10).astype(int) for name in ("lat", "lon")}
    merged: dict[str, tuple[tuple[str, ...], np.ndarray, dict[str, str]]] = {}
    time = None
    for path in paths:
        with xr.open_dataset(path, engine="h5netcdf") as tile:
            time = tile.time.values
            tenths = {k: np.rint(tile[k].values * 10).astype(int) for k in index}
            keep = {k: np.isin(tenths[k], index[k]) for k in index}
            rows, columns = (
                [int(np.flatnonzero(index[k] == t)[0]) for t in tenths[k][keep[k]]]
                for k in ("lat", "lon")
            )
            for name in UNITS:
                if name not in merged:
                    values = np.full((time.size, *grid.shape), np.nan, "float32")
                    merged[name] = (("time", "lat", "lon"), values, tile[name].attrs)
                values = tile[name].transpose("time", "lat", "lon").values
                merged[name][1][:, np.array(rows)[:, None], columns] = values[
                    :, keep["lat"]
                ][:, :, keep["lon"]]
    data = xr.Dataset(merged, coords={"time": time, "lat": grid.lat, "lon": grid.lon})
    data = data.where(grid)
    data.attrs = {
        "source": f"ERA5-Land hourly time series ({DATASET}), Copernicus Climate Data "
        "Store, doi:10.24381/ee82e357, CC-BY 4.0",
        "note": "Means of hourly values over local days, UTC+7. hurs and vpd are "
        "calculated from 2 m temperature and dewpoint. heat_index is the daily "
        "maximum of the hourly Heat Index.",
    }
    chunks = tuple(map(min, zip((366, 41, 41), data.tas.shape, strict=True)))
    encoding = {
        name: {"zlib": True, "complevel": 4, "chunksizes": chunks}
        for name in data.data_vars
    }
    partial = target.with_suffix(".part")
    data.to_netcdf(partial, engine="h5netcdf", encoding=encoding)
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
    with xr.open_dataset(args.grid, engine="h5netcdf") as data:
        cells = data[args.variable].isel(time=0, drop=True).transpose("lat", "lon").load()
    folder = args.output / f"tiles_{years[0]}_{years[1]}"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    tiles = find_tiles(cells)
    for number, tile in enumerate(tiles, 1):
        path = folder / f"lat{tile[0]:+03d}_lon{tile[1]:+04d}.nc"
        if not path.exists():
            fetch_tile(tile, years, path)
        paths.append(path)
        print(f"{number}/{len(tiles)} {path.name}", flush=True)
    target = args.output / f"era5_land_daily_{years[0]}_{years[1]}.nc"
    merge_tiles(paths, cells, target)
    print(target)


if __name__ == "__main__":
    main()
