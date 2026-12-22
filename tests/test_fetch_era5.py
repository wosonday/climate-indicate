import importlib.util
import zipfile
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

SCRIPT = Path(__file__).parents[1] / "scripts" / "fetch_era5_humidity.py"
SPEC = importlib.util.spec_from_file_location("fetch_era5_humidity", SCRIPT)
assert SPEC is not None
assert SPEC.loader is not None
era5 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(era5)


def hourly(t2m: np.ndarray, d2m: np.ndarray) -> xr.Dataset:
    time = np.arange("2000-12-31T00", "2002-01-01T00", dtype="datetime64[h]")
    return xr.Dataset(
        {"t2m": ("time", t2m), "d2m": ("time", d2m)},
        coords={"time": time.astype("datetime64[ns]")},
    )


SIZE = 366 * 24


def test_days_follow_vietnam_time() -> None:
    t2m = np.full(SIZE, 293.15)
    t2m[17:41] = 303.15  # 1 January in UTC+7
    days = era5.aggregate_to_days(hourly(t2m, np.full(SIZE, 283.15)), 2001, 2001)
    assert days.sizes["time"] == 365
    np.testing.assert_allclose(days.tas.values[:3], [30, 20, 20], atol=1e-4)
    # Reference saturation pressures: 1.228, 2.339 and 4.247 kPa at 10, 20, 30 degC.
    np.testing.assert_allclose(days.hurs.values[:2], [28.9, 52.5], atol=0.2)
    np.testing.assert_allclose(days.vpd.values[:2], [3.019, 1.111], atol=0.01)


def test_humidity_is_averaged_after_the_hourly_formula() -> None:
    t2m = np.tile([293.15, 303.15], SIZE // 2)
    days = era5.aggregate_to_days(hourly(t2m, np.full(SIZE, 283.15)), 2001, 2001)
    np.testing.assert_allclose(days.hurs.values, (28.9 + 52.5) / 2, atol=0.2)


def test_missing_hour_makes_the_day_missing_and_gaps_stop() -> None:
    t2m = np.full(SIZE, 293.15)
    t2m[20] = np.nan
    data = hourly(t2m, np.full(SIZE, 283.15))
    days = era5.aggregate_to_days(data, 2001, 2001)
    assert days.hurs.isnull().values.tolist() == [True] + [False] * 364
    with pytest.raises(ValueError, match="not complete"):
        era5.aggregate_to_days(data.drop_isel(time=100), 2001, 2001)


def create_grid() -> xr.DataArray:
    lat, lon = np.arange(8, 10, 0.1), np.arange(100, 102, 0.1)
    cells = xr.DataArray(
        np.zeros((20, 20), bool), dims=("lat", "lon"), coords={"lat": lat, "lon": lon}
    )
    cells[9, 10] = cells[10, 17] = cells[12, 19] = True
    return cells


def write_tile(path: Path, tile: tuple[int, ...], **extremes: float) -> None:
    south, north, west, east = tile
    lat, lon = np.arange(south, north + 1) / 10, np.arange(west, east + 1) / 10
    values = (lat[:, None] * 1000 + lon)[None].astype("float32")
    xr.Dataset(
        dict.fromkeys(era5.UNITS, (("time", "lat", "lon"), values)),
        coords={"time": [np.datetime64("2001-01-01", "ns")], "lat": lat, "lon": lon},
        attrs=dict.fromkeys(era5.LIMITS, 30.0) | extremes,
    ).to_netcdf(path, engine="h5netcdf")


def test_tiles_are_placed_on_the_grid(tmp_path: Path) -> None:
    cells = create_grid()
    tiles = era5.find_tiles(cells)
    assert tiles == [(89, 89, 1010, 1010), (90, 92, 1017, 1019)]
    assert era5.build_request(tiles[1], 1980, 2014)["area"] == [
        9.25,
        101.65,
        8.95,
        101.95,
    ]
    paths = [tmp_path / f"{number}.nc" for number in range(2)]
    for path, tile in zip(paths, tiles, strict=True):
        write_tile(path, tile)
    target = tmp_path / "merged.nc"
    era5.merge_tiles(paths, cells.transpose("lon", "lat"), target)
    with xr.open_dataset(target, engine="h5netcdf") as merged:
        assert set(merged.data_vars) == set(era5.UNITS)
        np.testing.assert_array_equal(merged.hurs[0].notnull(), cells)
        assert merged.hurs[0, 9, 10].item() == pytest.approx(9001, abs=0.01)
        assert merged.hurs[0, 12, 19].item() == pytest.approx(9301.9, abs=0.01)
        np.testing.assert_array_equal(merged.lat, cells.lat)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("highest_hourly_hurs", 112.1),
        ("highest_hourly_tas", 61.0),
        ("lowest_hourly_tas", -91.0),
        ("highest_hourly_hurs", np.nan),
    ],
)
def test_impossible_hours_stop_the_merge(
    tmp_path: Path, name: str, value: float
) -> None:
    t2m = np.full(SIZE, 303.15)
    t2m[30] = 334.15
    days = era5.aggregate_to_days(hourly(t2m, np.full(SIZE, 305.15)), 2001, 2001)
    assert days.attrs["highest_hourly_tas"] == pytest.approx(61)
    assert days.attrs["highest_hourly_hurs"] == pytest.approx(112.1, abs=0.1)
    path = tmp_path / "tile.nc"
    write_tile(path, (89, 89, 1010, 1010), **{name: value})
    with pytest.raises(ValueError, match=name):
        era5.merge_tiles([path], create_grid(), tmp_path / "merged.nc")
    assert not (tmp_path / "merged.nc").exists()


def test_shifted_grid_is_rejected() -> None:
    cells = create_grid()
    with pytest.raises(ValueError, match="lon is not on the 0.1 degree"):
        era5.find_tiles(cells.assign_coords(lon=cells.lon + 0.04))


def test_cell_missing_on_the_first_day_is_kept() -> None:
    values = xr.DataArray(
        [[[np.nan, np.nan]], [[1.0, np.nan]]], dims=("time", "lat", "lon")
    )
    values = values.assign_coords(lat=[8.9], lon=[101.0, 101.1])
    assert era5.find_cells_with_data(values).values.tolist() == [[True, False]]
    late = xr.concat([values * np.nan] * 600 + [values], dim="time")
    assert era5.find_cells_with_data(late).values.tolist() == [[True, False]]


def test_heat_index_is_the_hottest_hour() -> None:
    # 32 degC at 70% humidity has a Heat Index of 40.4 degC; the dewpoint is 25.85 degC.
    t2m = np.full(SIZE, 299.15)
    t2m[30] = 305.15
    days = era5.aggregate_to_days(hourly(t2m, np.full(SIZE, 299.0)), 2001, 2001)
    assert days.heat_index[0].item() == pytest.approx(40.4, abs=0.2)
    assert days.heat_index[1].item() < 30


@pytest.mark.parametrize(
    ("fahrenheit", "hurs", "adjustment"),
    [(84.9, 98, 0.546), (95, 5, -2.0), (100, 90, 0)],
)
def test_heat_index_has_the_weather_service_adjustments(
    fahrenheit: float, hurs: float, adjustment: float
) -> None:
    t, r = fahrenheit, hurs
    # Published regression: https://www.wpc.ncep.noaa.gov/html/heatindex_equation.shtml
    terms = [1, t, r, t * r, t**2, r**2, t**2 * r, t * r**2, t**2 * r**2]
    factors = [
        *(-42.379, 2.04901523, 10.14333127, -0.22475541, -0.00683783),
        *(-0.05481717, 0.00122874, 0.00085282, -0.00000199),
    ]
    expected = (np.dot(terms, factors) + adjustment - 32) / 1.8
    tas = xr.DataArray((fahrenheit - 32) / 1.8)
    actual = era5.calculate_hourly_heat_index(tas, xr.DataArray(float(hurs)))
    assert actual.item() == pytest.approx(expected, abs=1e-6)


def test_tile_in_the_sea_stays_missing(tmp_path: Path) -> None:
    sea = era5.aggregate_to_days(
        hourly(np.full(SIZE, np.nan), np.full(SIZE, np.nan)), 2001, 2001
    )
    sea = sea.expand_dims(lat=[8.9], lon=[101.0])
    path = tmp_path / "sea.nc"
    sea.to_netcdf(path, engine="h5netcdf")
    era5.merge_tiles([path], create_grid(), tmp_path / "merged.nc")
    with xr.open_dataset(tmp_path / "merged.nc", engine="h5netcdf") as merged:
        assert merged.hurs.isnull().all()


def test_simple_heat_index_is_averaged_with_the_temperature() -> None:
    # The weather service averages the simple formula with the temperature before
    # comparing with 80 degF: 79 degF at 90% gives 79.9 degF, so no regression.
    tas, hurs = xr.DataArray((79 - 32) / 1.8), xr.DataArray(90.0)
    simple = 0.5 * (79 + 61 + 11 * 1.2 + 90 * 0.094)
    expected = ((simple + 79) / 2 - 32) / 1.8
    actual = era5.calculate_hourly_heat_index(tas, hurs)
    assert actual.item() == pytest.approx(expected)


def test_request_has_the_day_before_and_both_variables() -> None:
    request = era5.build_request(era5.Tile(89, 89, 1010, 1010), 1980, 2014)
    assert request["date"] == ["1979-12-31/2014-12-31"]
    assert request["variable"] == ["2m_temperature", "2m_dewpoint_temperature"]


def test_slight_supersaturation_becomes_saturation() -> None:
    days = era5.aggregate_to_days(
        hourly(np.full(SIZE, 293.15), np.full(SIZE, 293.25)), 2001, 2001
    )
    assert (days.hurs == 100).all()
    assert (days.vpd == 0).all()


def test_archive_with_a_missing_row_is_rejected(tmp_path: Path) -> None:
    source, archive = tmp_path / "source.nc", tmp_path / "tile.zip"
    values = np.arange(4.0).reshape(1, 2, 2)
    xr.Dataset(
        {"t2m": (("valid_time", "latitude", "longitude"), values)},
        coords={"valid_time": [0], "latitude": [9.0, 8.9], "longitude": [101.0, 101.1]},
    ).to_netcdf(source, engine="h5netcdf")
    with zipfile.ZipFile(archive, "w") as content:
        content.write(source, "data.nc")
    tile = era5.Tile(89, 90, 1010, 1011)
    data = era5.read_archive(archive, tmp_path, tile)
    assert data.t2m.sel(lat=8.9, lon=101.0, method="nearest").item() == 2
    with pytest.raises(ValueError, match="lat differs"):
        era5.read_archive(archive, tmp_path, tile._replace(south=88))


def test_saved_tile_must_fit_the_run(tmp_path: Path) -> None:
    tile, path = era5.Tile(89, 89, 1010, 1010), tmp_path / "tile.nc"
    days = era5.aggregate_to_days(
        hourly(np.full(SIZE, 293.15), np.full(SIZE, 283.15)), 2001, 2001
    ).expand_dims(lat=[8.9], lon=[101.0])
    days.to_netcdf(path, engine="h5netcdf")
    era5.check_saved_tile(path, tile, (2001, 2001))
    with pytest.raises(ValueError, match="another version"):
        era5.check_saved_tile(path, tile, (2001, 2002))
    with pytest.raises(ValueError, match="lon differs"):
        era5.check_saved_tile(path, tile._replace(east=1011), (2001, 2001))
    old = tmp_path / "old.nc"
    days.drop_attrs(deep=False).to_netcdf(old, engine="h5netcdf")
    with pytest.raises(ValueError, match="another version"):
        era5.check_saved_tile(old, tile, (2001, 2001))


def test_grid_needs_coordinates_and_small_integers_do_not_overflow() -> None:
    values = xr.DataArray(np.ones((1, 1, 1)), dims=("time", "lat", "lon"))
    with pytest.raises(ValueError, match="no 'lat' coordinate"):
        era5.find_cells_with_data(values)
    with pytest.raises(ValueError, match="every 0.1 degree"):
        era5.find_cells_with_data(
            xr.DataArray(
                np.ones((1, 1, 2)),
                dims=("time", "lat", "lon"),
                coords={"lat": [8.9], "lon": [101.0, 101.2]},
            )
        )
    with pytest.raises(ValueError, match="no data"):
        era5.find_tiles(create_grid() & False)
    lon = xr.DataArray(np.array([106], "int8"), dims="lon", name="lon")
    assert era5.get_tenths(lon).tolist() == [1060]


def test_tiles_with_different_days_are_not_merged(tmp_path: Path) -> None:
    paths = [tmp_path / "a.nc", tmp_path / "b.nc"]
    write_tile(paths[0], (89, 89, 1010, 1010))
    write_tile(tmp_path / "source.nc", (90, 92, 1017, 1019))
    with xr.open_dataset(tmp_path / "source.nc", engine="h5netcdf") as data:
        later = data.assign_coords(time=data.time + np.timedelta64(1, "D"))
        later.to_netcdf(paths[1], engine="h5netcdf")
    with pytest.raises(ValueError, match="days differ"):
        era5.merge_tiles(paths, create_grid(), tmp_path / "merged.nc")
