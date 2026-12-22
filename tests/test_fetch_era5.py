import importlib.util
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


def test_tiles_are_placed_on_the_grid(tmp_path: Path) -> None:
    lat, lon = np.arange(8, 10, 0.1), np.arange(100, 102, 0.1)
    cells = xr.DataArray(
        np.full((20, 20), np.nan), dims=("lat", "lon"), coords={"lat": lat, "lon": lon}
    )
    cells[9, 10] = cells[10, 19] = 1.0  # 8.9 N 101.0 E and 9.0 N 101.9 E
    tiles = era5.find_tiles(cells)
    assert tiles == [(8, 101), (9, 101)]
    paths = []
    for south, west in tiles:
        rows, columns = south + np.arange(10) / 10, west + np.arange(10) / 10
        values = (rows[:, None] * 1000 + columns)[None].astype("float32")
        path = tmp_path / f"{south}.nc"
        xr.Dataset(
            dict.fromkeys(era5.UNITS, (("time", "lat", "lon"), values)),
            coords={
                "time": [np.datetime64("2001-01-01", "ns")],
                "lat": rows,
                "lon": columns,
            },
        ).to_netcdf(path, engine="h5netcdf")
        paths.append(path)
    target = tmp_path / "merged.nc"
    era5.merge_tiles(paths, cells, target)
    with xr.open_dataset(target, engine="h5netcdf") as merged:
        assert merged.tas.count() == 2
        assert merged.tas[0, 9, 10].item() == pytest.approx(9001, abs=0.01)
        assert merged.tas[0, 10, 19].item() == pytest.approx(9101.9, abs=0.01)


def test_heat_index_is_the_hottest_hour() -> None:
    # 32 degC at 70% humidity has a Heat Index of 40.4 degC; the dewpoint is 25.85 degC.
    t2m = np.full(SIZE, 299.15)
    t2m[30] = 305.15
    days = era5.aggregate_to_days(hourly(t2m, np.full(SIZE, 299.0)), 2001, 2001)
    assert days.heat_index[0].item() == pytest.approx(40.4, abs=0.2)
    assert days.heat_index[1].item() < 30
