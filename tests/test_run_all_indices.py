"""End-to-end run of every index from CSV and from one NetCDF file per variable."""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from climate_indicate import runner
from climate_indicate.config import INDEX_VARIABLES
from climate_indicate.runner import run

STATIONS = ["007", "ST02"]
UNITS = {
    "pr": "mm d-1",
    "tasmax": "degC",
    "tasmin": "degC",
    "tas": "degC",
    "hurs": "%",
    "vpd_hourly": "kPa",
    "heat_index_hourly": "degC",
    "q": "m3 s-1",
}
OPTIONS: dict[str, dict[str, Any]] = {
    "spi": {"scales": [1, 3]},
    "sri": {"scales": [3]},
    "flow_duration": {"exceedance": [5, 95]},
    "hot_days": {"threshold": 33.0},
    "heat_index": {"threshold": 38.0},
    "rain_days": {"thresholds": [5, 12.5]},
    "spi_drought": {"scale": 1},
    "sri_drought": {"scale": 6},
    "low_flow": {"exceedance": 90},
    "aep_q_max": {"percent": [5, 10], "period": [1985, 2010]},
}


def _create_weather() -> xr.Dataset:
    time = pd.date_range("1981-01-01", "2012-12-31", freq="D")
    rng = np.random.default_rng(3)
    shape = (time.size, len(STATIONS))
    season = 5 * np.sin(2 * np.pi * (time.dayofyear.to_numpy() - 100) / 365.25)
    tas = 26 + season[:, None] + rng.normal(0, 1.5, shape)
    values = {
        "pr": rng.gamma(2, 3, shape),
        "tasmax": tas + rng.uniform(3, 7, shape),
        "tasmin": tas - rng.uniform(2, 6, shape),
        "tas": tas,
        "hurs": rng.uniform(55, 95, shape),
        "vpd_hourly": rng.uniform(0.2, 3, shape),
        "heat_index_hourly": tas + rng.uniform(4, 14, shape),
        "q": rng.gamma(2, 50, shape),
    }
    return xr.Dataset(
        {
            name: (("time", "station"), data, {"units": UNITS[name], "long_name": name})
            for name, data in values.items()
        },
        coords={"time": time, "station": STATIONS},
    )


def _run(
    folder: Path, name: str, inputs: dict[str, Any], ids: Iterable[str] = INDEX_VARIABLES
) -> Path:
    payload = {
        "input": inputs,
        "year_start_month": 5,
        "reference_period": [1981, 2010],
        "indices": [{"id": i, **OPTIONS.get(i, {})} for i in ids],
        "output": {"path": name},
    }
    config = folder / f"{name}.yaml"
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return run(config)


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    folder = tmp_path_factory.mktemp("all")
    weather = _create_weather()
    (folder / "csv").mkdir()
    for station in STATIONS:
        frame = weather.sel(station=station, drop=True).to_dataframe()
        frame.to_csv(folder / "csv" / f"{station}.csv", index_label="date")
    pd.DataFrame(
        {"id": STATIONS, "name": ["Hue", "Hanoi"], "lat": [16.5, 21], "lon": [107, 105]}
    ).to_csv(folder / "stations.csv", index=False)
    for name in UNITS:
        weather[[name]].to_netcdf(folder / f"{name}.nc", engine="h5netcdf")

    from_csv = _run(
        folder,
        "from_csv",
        {
            "format": "csv",
            "path": "csv",
            "metadata": "stations.csv",
            "variables": {n: {"name": n, "units": u} for n, u in UNITS.items()},
        },
    )
    from_netcdf = _run(
        folder,
        "from_netcdf",
        {
            "format": "netcdf",
            "variables": {n: {"name": n, "path": f"{n}.nc"} for n in UNITS},
        },
    )
    return from_csv.parent, from_netcdf.parent


@pytest.mark.parametrize("index_id", list(INDEX_VARIABLES))
def test_formats_agree(results: tuple[Path, Path], index_id: str) -> None:
    csv_folder, netcdf_folder = results
    table = pd.read_csv(csv_folder / f"{index_id}.csv", dtype={"station": str})
    axis = {"flow_duration": "exceedance"}.get(index_id, "time")
    if index_id.startswith("aep_"):
        axis = "aep"
    if axis == "time":
        table["time"] = pd.to_datetime(table["time"])
    from_csv = table.set_index([axis, "station"]).to_xarray()
    with xr.open_dataset(netcdf_folder / f"{index_id}.nc", engine="h5netcdf") as data:
        from_netcdf = data.load()
    assert set(from_csv.data_vars) == set(from_netcdf.data_vars)
    for name, expected in from_netcdf.data_vars.items():
        # A description of the daily input does not fit the index.
        assert expected.attrs["units"]
        assert list(expected.attrs) == ["units"]
        assert expected.notnull().any()
        actual = from_csv[name].sel(station=expected.station)
        np.testing.assert_array_equal(actual[axis], expected[axis])
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)


def test_blocks_and_memory_agree(
    results: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded = results[1]
    monkeypatch.setattr(runner, "MAX_LOADED_BYTES", 0)
    variables = {n: {"name": n, "path": f"{n}.nc"} for n in UNITS}
    ids = ["rx5day", "tx90p", "vpd", "heat_index", "q7min", "bfi", "sri", "aep_txx"]
    lazy = _run(
        loaded.parent, "lazy", {"format": "netcdf", "variables": variables}, ids
    ).parent
    for index_id in ids:
        with (
            xr.open_dataset(loaded / f"{index_id}.nc", engine="h5netcdf") as expected,
            xr.open_dataset(lazy / f"{index_id}.nc", engine="h5netcdf") as actual,
        ):
            xr.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
            for name, values in expected.data_vars.items():
                assert actual[name].attrs == values.attrs


def test_only_small_input_is_loaded(
    results: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = results[1].parent
    inputs = {
        "format": "netcdf",
        "variables": {"tasmax": {"name": "tasmax", "path": "tasmax.nc"}},
    }
    chunks: list[object] = []

    def _record(tasmax: xr.DataArray, **_: object) -> xr.Dataset:
        chunks.append(tasmax.chunks)
        return xr.Dataset({"txx": tasmax[:1]})

    monkeypatch.setitem(runner._INDICES, "txx", _record)
    _run(folder, "small", inputs, ["txx"])
    monkeypatch.setattr(runner, "MAX_LOADED_BYTES", 1000)
    _run(folder, "large", inputs, ["txx"])
    assert chunks[0] is None
    assert chunks[1] is not None


def test_hourly_columns_stand_beside_the_daily_ones(
    results: tuple[Path, Path],
) -> None:
    columns = set(pd.read_csv(results[0] / "vpd.csv").columns)
    assert {"vpd", "vpd_hourly", "vpd_hourly_missing_days"} <= columns
    columns = set(pd.read_csv(results[0] / "heat_index.csv").columns)
    assert {"heat_index_max", "heat_index_days", "heat_index_hourly_max"} <= columns


def test_options_and_order_reach_the_functions(results: tuple[Path, Path]) -> None:
    weather = _create_weather()
    years = slice("1981-05-01", "2012-04-30")
    with xr.open_dataset(results[1] / "hot_days.nc", engine="h5netcdf") as data:
        total = data.hot_days.sel(time=years).sum()
    assert total == (weather.tasmax.sel(time=years) >= 33).sum()
    with xr.open_dataset(results[1] / "heat_index.nc", engine="h5netcdf") as data:
        total = data.heat_index_hourly_days.sel(time=years).sum()
    assert total == (weather.heat_index_hourly.sel(time=years) >= 38).sum()
    with xr.open_dataset(results[1] / "dtr.nc", engine="h5netcdf") as data:
        assert 7 < data.dtr.mean() < 11
    with xr.open_dataset(results[1] / "txx.nc", engine="h5netcdf") as data:
        assert set(data.time.dt.month.values) == {5}


def test_manifest_lists_every_file(results: tuple[Path, Path]) -> None:
    for folder, suffix in zip(results, (".csv", ".nc"), strict=True):
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["output_files"] == [f"{i}{suffix}" for i in INDEX_VARIABLES]
        assert set(manifest["input_paths"]) == set(UNITS)


def test_one_csv_for_all_stations_gives_the_same_tables(
    results: tuple[Path, Path], tmp_path: Path
) -> None:
    flow = _create_weather()["q"].to_pandas()
    flow.index = pd.DatetimeIndex(flow.index).strftime("%Y%m%d")
    flow.to_csv(tmp_path / "flow.csv", index_label="date", na_rep="NA")
    ids = [i for i, names in INDEX_VARIABLES.items() if names == ("q",)]
    payload = {
        "input": {
            "format": "csv",
            "path": "flow.csv",
            "variables": {"q": {"name": "q", "units": "m3 s-1"}},
        },
        "year_start_month": 5,
        "reference_period": [1981, 2010],
        "indices": [{"id": i, **OPTIONS.get(i, {})} for i in ids],
        "output": {"path": "out"},
    }
    (tmp_path / "wide.yaml").write_text(yaml.safe_dump(payload), encoding="utf-8")
    run(tmp_path / "wide.yaml")
    assert len(ids) == 23
    for index_id in ids:
        first, second = (
            pd.read_csv(folder / f"{index_id}.csv", dtype={"station": str})
            for folder in (results[0], tmp_path / "out")
        )
        pd.testing.assert_frame_equal(first, second)
