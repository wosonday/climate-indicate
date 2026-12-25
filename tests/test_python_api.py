"""The top-level Python API: names, readers without a config, and the docs samples."""

import re
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import climate_indicate as ci
from climate_indicate.config import InputConfig, VariableConfig
from climate_indicate.readers import read_dataset

ROOT = Path(__file__).parents[1]
GUIDE = "docs/user-guide/README.md"


def test_every_public_name_resolves() -> None:
    assert len(set(ci.__all__)) == len(ci.__all__)
    assert set(ci.__all__) == set(ci._SOURCES)
    assert all(callable(getattr(ci, name)) for name in ci.__all__)
    unknown = "calculate_nothing"
    with pytest.raises(AttributeError, match="no attribute 'calculate_nothing'"):
        getattr(ci, unknown)


def test_public_names_are_the_steps_of_the_work() -> None:
    # reports/python-api/make_data.py counts the names in the same groups
    steps = ("read_", "prepare", "find_", "calculate_")
    assert [name for name in ci.__all__ if not name.startswith(steps)] == []


def test_import_is_light_and_first_use_is_quiet() -> None:
    code = (
        "import sys, climate_indicate as ci\n"
        "assert not {'xarray', 'pandas', 'xclim', 'pydantic'} & set(sys.modules)\n"
        "assert set(ci.__all__) <= set(dir(ci))\n"
        "ci.calculate_vpd, ci.calculate_spi, ci.read_netcdf\n"
        "assert 'xclim' in sys.modules\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")


@pytest.fixture
def inputs(tmp_path: Path) -> Path:
    """Write the same small temperatures and flow in each layout."""
    days = pd.date_range("2001-01-01", "2001-03-01", name="date").delete(5)
    warm = np.random.default_rng(3).uniform(20, 30, (days.size, 2)).round(1)
    folder = tmp_path / "stations"
    folder.mkdir()
    for number, station in enumerate(("007", "B")):
        table = {"tx": warm[:, number] + 273.15, "tn": warm[:, number] - 6}
        pd.DataFrame(table, days).to_csv(folder / f"{station}.csv")
    (tmp_path / "list.csv").write_text(
        "id,name,lat,lon\n007,Huế,16.5,107.6\nB,Ba,13,109\n", encoding="utf-8"
    )
    pd.DataFrame(warm, days, ["007", "B"]).to_csv(tmp_path / "flow.csv")
    coords = {"time": days.to_numpy(), "x": [0, 1]}
    grids = xr.Dataset(
        {
            "tx": (("time", "x"), warm + 273.15, {"units": "K"}),
            "tn": (("time", "x"), warm - 6),
        },
        coords=coords,
    )
    grids.to_netcdf(tmp_path / "both.nc", engine="h5netcdf")
    grids[["tx"]].to_netcdf(tmp_path / "tx.nc", engine="h5netcdf")
    grids[["tn"]].to_netcdf(tmp_path / "tn.nc", engine="h5netcdf")
    return tmp_path


def test_read_stations_equals_read_dataset(inputs: Path) -> None:
    config = InputConfig(
        format="csv",
        path=inputs / "stations",
        metadata=inputs / "list.csv",
        variables={
            "tasmax": VariableConfig(name="tx", units="K"),
            "tasmin": VariableConfig(name="tn", units="degC"),
        },
    )
    result = ci.read_stations(
        str(inputs / "stations"),
        inputs / "list.csv",
        tasmax=("tx", "K"),
        tasmin=("tn", "degC"),
    )
    xr.testing.assert_identical(result, read_dataset(config))
    assert result.tasmax.attrs["units"] == "degC"
    assert result.sizes == {"time": 60, "station": 2}


@pytest.mark.parametrize("stations", [None, "list.csv"])
def test_read_station_table_equals_read_dataset(
    inputs: Path, stations: str | None
) -> None:
    metadata = None if stations is None else inputs / stations
    config = InputConfig(
        format="csv",
        path=inputs / "flow.csv",
        metadata=metadata,
        variables={"q": VariableConfig(name="q", units="l s-1")},
    )
    result = ci.read_station_table(inputs / "flow.csv", "q", "l s-1", metadata)
    xr.testing.assert_identical(result, read_dataset(config))
    assert ("lat" in result.coords) == (stations is not None)


def test_station_table_needs_no_csv_suffix(inputs: Path) -> None:
    path = (inputs / "flow.csv").rename(inputs / "flow.txt")
    assert ci.read_station_table(path, "q", "m3 s-1").sizes["station"] == 2


@pytest.mark.parametrize("one_file", [True, False])
def test_read_netcdf_equals_read_dataset(inputs: Path, one_file: bool) -> None:
    both = inputs / "both.nc"
    files = {"tasmin": str(inputs / "tn.nc"), "tasmax": inputs / "tx.nc"}
    config = InputConfig(
        format="netcdf",
        path=both if one_file else None,
        variables={
            "tasmax": VariableConfig(name="tx", path=None if one_file else files["tasmax"]),
            "tasmin": VariableConfig(
                name="tn", units="degC", path=None if one_file else Path(files["tasmin"])
            ),
        },
    )
    with (
        ci.read_netcdf(
            both if one_file else files, tasmax="tx", tasmin=("tn", "degC")
        ) as result,
        read_dataset(config) as expected,
    ):
        assert result.tasmax.chunks is not None
        xr.testing.assert_identical(result.load(), expected.load())
    # Windows refuses to delete a file that is still open.
    for path in (both, *map(Path, files.values())):
        path.unlink()


def test_readers_replace_codes_of_missing_values(tmp_path: Path) -> None:
    days = pd.date_range("2001-01-01", periods=4, name="date")
    rain = pd.DataFrame({"A": [1.0, -99.0, 3.0, -99.9]}, days)
    rain.to_csv(tmp_path / "table.csv")
    rain.set_axis(["rain"], axis="columns").to_csv(tmp_path / "A.csv")
    (tmp_path / "list.csv").write_text("id,name,lat,lon\nA,Hue,16.5,107.6\n")
    values = (("time", "x"), rain.to_numpy("float32"), {"units": "mm"})
    grid = xr.Dataset({"tp": values}, {"time": days.to_numpy()})
    grid.to_netcdf(tmp_path / "grid.nc", engine="h5netcdf")
    # Values of 32 bits, rounded in proportion to the large offset.
    packing = {"scale_factor": np.float32(0.1), "add_offset": np.float32(3000)}
    packing |= {"dtype": "int16", "_FillValue": -32768}
    grid.to_netcdf(tmp_path / "packed.nc", engine="h5netcdf", encoding={"tp": packing})

    codes = [-99, -99.9]
    source = tmp_path / "table.csv"
    with (
        ci.read_netcdf(tmp_path / "grid.nc", pr="tp", missing=codes) as grid,
        ci.read_netcdf(tmp_path / "packed.nc", pr="tp", missing=codes) as packed,
    ):
        results = [
            ci.read_station_table(source, "pr", "mm", missing=codes).pr,
            ci.read_stations(tmp_path, tmp_path / "list.csv", pr=("rain", "mm"), missing=codes).pr,
            grid.pr.load(),
            packed.pr.load(),
        ]
    for result in results:
        np.testing.assert_allclose(result.values[:, 0], [1, np.nan, 3, np.nan], atol=1e-3)
    with pytest.raises(ValueError, match="outside -0.01 to 3000"):
        ci.read_station_table(source, "pr", "mm", missing=-99)


def test_tables_and_arrays_equal_files(inputs: Path) -> None:
    table = pd.read_csv(inputs / "flow.csv", index_col="date", parse_dates=True)
    from_file = ci.read_station_table(inputs / "flow.csv", "q", "l s-1").q
    xr.testing.assert_identical(ci.prepare(table, "q", "l s-1"), from_file)
    with (
        ci.read_netcdf(inputs / "both.nc", tasmax="tx") as grid,
        xr.open_dataset(inputs / "both.nc", engine="h5netcdf") as source,
    ):
        xr.testing.assert_identical(ci.prepare(source.tx, "tasmax"), grid.tasmax.load())


def test_wrong_arguments_are_named(inputs: Path) -> None:
    folder, stations = inputs / "stations", inputs / "list.csv"
    with pytest.raises(ValueError, match="Unknown variable 'rain'; choose from pr,"):
        ci.read_stations(folder, stations, rain=("rain", "mm d-1"))
    with pytest.raises(ValueError, match="Name at least one variable: pr,"):
        ci.read_stations(folder, stations)
    wrong_sources: list[Any] = ["tx", ("tx",), ("tx", " "), ("tx", None)]
    for wrong in wrong_sources:
        with pytest.raises(ValueError, match=r"tasmax: expected \(column, units\)"):
            ci.read_stations(folder, stations, tasmax=wrong)
    with pytest.raises(NotADirectoryError, match="folder: no such folder"):
        ci.read_stations(stations, folder, tasmax=("tx", "K"))
    with pytest.raises(ValueError, match=r"007\.csv: missing column 'tmax'"):
        ci.read_stations(folder, stations, tasmax=("tmax", "K"))
    with pytest.raises(ValueError, match="Unknown variable 'm3 s-1'"):
        ci.read_station_table(inputs / "flow.csv", "m3 s-1", "q")
    wrong_units: list[Any] = [("q", "m3 s-1"), "", None]
    for wrong in wrong_units:
        with pytest.raises(ValueError, match="units: expected text"):
            ci.read_station_table(inputs / "flow.csv", "q", wrong)
    with pytest.raises(FileNotFoundError, match="path: no such file"):
        ci.read_station_table(folder, "q", "m3 s-1")
    with pytest.raises(ValueError, match=r"tasmax: expected a name or \(name, units\)"):
        ci.read_netcdf(inputs / "both.nc", tasmax=("tx", ""))
    with pytest.raises(ValueError, match=r"path has files for \['tasmin'\]"):
        ci.read_netcdf({"tasmin": inputs / "tn.nc"}, tasmax="tx")
    with pytest.raises(ValueError, match="Missing tasmin units"):
        ci.read_netcdf(inputs / "both.nc", tasmin="tn")
    placeholder = xr.Dataset({"pr": ("time", [1.0], {"units": "var_unit"})}, {"time": [0]})
    placeholder.time.attrs["units"] = "days since 2001-01-01"
    placeholder.to_netcdf(inputs / "rain.nc", engine="h5netcdf")
    with pytest.raises(ValueError, match=r"'var_unit'; .* pr=\(\"name in file\", \"mm d-1\"\)"):
        ci.read_netcdf(inputs / "rain.nc", pr="pr")
    with pytest.raises(ValueError, match="tasmax: file units K conflict"):
        ci.read_netcdf(inputs / "both.nc", tasmax=("tx", "degC"))


def _get_blocks(page: str, language: str) -> list[str]:
    text = (ROOT / page).read_text(encoding="utf-8")
    return re.findall(rf"^```{language}\n(.*?)^```", text, re.DOTALL | re.MULTILINE)


def _write_grid(path: str, end: str, **values: tuple[float, str]) -> None:
    time = pd.date_range("1980-01-01", end)
    noise = np.random.default_rng(5).normal(0, 0.01, (time.size, 2))
    variables = {
        name: (("time", "x"), mean * (1 + noise), {"units": units})
        for name, (mean, units) in values.items()
    }
    data = xr.Dataset(variables, coords={"time": time})
    data.to_netcdf(path, engine="h5netcdf")


def _write_docs_inputs() -> dict[str, object]:
    """Write the files that the pages name, and return the arrays they assume."""
    _write_grid("humidity.nc", "1981-12-31", t2m=(300, "K"), rh=(60, "%"))
    _write_grid("tasmax_day.nc", "1981-12-31", tasmax=(33, "degC"))
    _write_grid("tasmin_day.nc", "1981-12-31", tasmin=(290, "K"))
    _write_grid("model_tasmax.nc", "2100-12-31", tasmax=(33, "degC"))
    _write_grid("model_tasmin.nc", "2100-12-31", tasmin=(17, "degC"))
    Path("data/era5").mkdir(parents=True)
    _write_grid(
        "data/era5/era5_land_daily_1980_2014.nc",
        "1981-12-31",
        tas=(27, "degC"),
        hurs=(60, "%"),
        vpd=(1.5, "kPa"),
        heat_index=(35, "degC"),
    )
    table = "date,Q_BA_0001,Q_BA_0003\n2001-01-01,12.5,30.1\n2001-01-02,12,30\n"
    Path("daily_streamflow.csv").write_text(table, encoding="utf-8")
    pd.read_csv("daily_streamflow.csv").to_parquet("daily_streamflow.parquet")
    with xr.open_dataset("tasmax_day.nc", engine="h5netcdf") as grid:
        rain = grid.rename(tasmax="tp").assign_attrs() * 0 + 5
        rain.tp.attrs["units"] = "mm"
        rain.to_zarr("rain.zarr", consolidated=False)
    script = runpy.run_path(str(ROOT / "docs/examples/make_temperature_example.py"))
    script["main"](Path("../climate-example"))
    time = pd.date_range("2001-01-01", periods=72, freq="h")
    hourly = xr.DataArray(np.full(72, 300.0), {"time": time}, "time")
    return {"hourly": hourly.assign_attrs(units="K")}


@pytest.mark.parametrize(
    "page",
    [
        "README.md",
        GUIDE,
        "docs/user-guide/python-api.md",
        "docs/user-guide/input-data-and-conventions.md",
        "docs/user-guide/yaml-and-cli.md",
        "docs/temperature-indices.md",
        "docs/climate-scenarios.md",
    ],
)
def test_python_samples_of_the_docs_run(
    page: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    names = _write_docs_inputs()
    exec(_get_blocks(GUIDE, "python")[0], {})  # the made-up stations
    if page.endswith("yaml-and-cli.md"):
        Path("config.yaml").write_text(_get_blocks(page, "yaml")[0], encoding="utf-8")
    blocks = _get_blocks(page, "python")
    assert blocks
    for block in blocks:
        exec(compile(block, page, "exec"), names)
