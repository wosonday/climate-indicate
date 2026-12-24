"""Parquet files of stations and Zarr stores of grids."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import climate_indicate as ci


@pytest.fixture
def flow() -> pd.DataFrame:
    days = pd.date_range("2001-01-01", periods=5, name="date").delete(3)
    return pd.DataFrame({"007": [1.5, np.nan, 3, 4], "B": [5.0, 6, 7, 8]}, days)


def _read_flow(path: Path, **options: Any) -> xr.DataArray:
    return ci.read_station_table(path, "q", "m3 s-1", **options).q


@pytest.mark.parametrize(
    "dates",
    [
        None,
        lambda days: days,
        lambda days: days + pd.Timedelta(hours=12),
        lambda days: days.date,
        lambda days: days.strftime("%Y-%m-%d"),
        lambda days: days.strftime("%Y%m%d").astype(int),
    ],
    ids=["index", "datetime", "noon", "date", "text", "integer"],
)
def test_parquet_table_equals_csv(tmp_path: Path, flow: pd.DataFrame, dates: Any) -> None:
    flow.to_csv(tmp_path / "flow.csv")
    saved = flow.rename_axis(None)
    if dates is not None:
        saved = flow.reset_index(drop=True)
        saved.insert(1, "date", dates(flow.index))
    saved.to_parquet(tmp_path / "flow.PARQUET")
    result = _read_flow(tmp_path / "flow.PARQUET")
    xr.testing.assert_identical(result, _read_flow(tmp_path / "flow.csv"))
    assert result.station.values.tolist() == ["007", "B"]
    assert result.sizes["time"] == 5


def test_station_files_are_csv_or_parquet(tmp_path: Path, flow: pd.DataFrame) -> None:
    stations = tmp_path / "list.csv"
    stations.write_text("id,name,lat,lon\n007,Hue,16.5,107.6\nB,Ba,13,109\n")
    for station in flow:
        flow[[station]].set_axis(["flow"], axis="columns").to_csv(tmp_path / f"{station}.csv")
    expected = ci.read_stations(tmp_path, stations, q=("flow", "l s-1"))
    # The hour of a day can differ between stations.
    noon = flow[["B"]].set_axis(["flow"], axis="columns")
    noon.set_axis(flow.index + pd.Timedelta(hours=12)).to_parquet(tmp_path / "B.parquet")
    with pytest.raises(ValueError, match=r"both B\.csv and B\.parquet"):
        ci.read_stations(tmp_path, stations, q=("flow", "l s-1"))
    (tmp_path / "B.csv").unlink()
    result = ci.read_stations(tmp_path, stations, q=("flow", "l s-1"))
    xr.testing.assert_identical(result, expected)
    pd.read_csv(stations, dtype={"id": str}).to_parquet(tmp_path / "list.parquet")
    result = ci.read_stations(tmp_path, tmp_path / "list.parquet", q=("flow", "l s-1"))
    xr.testing.assert_identical(result, expected)
    (tmp_path / "B.parquet").unlink()
    with pytest.raises(FileNotFoundError, match=r"no B\.csv or B\.parquet"):
        ci.read_stations(tmp_path, stations, q=("flow", "l s-1"))


def test_station_numbers_become_text(tmp_path: Path, flow: pd.DataFrame) -> None:
    flow.set_axis([48820, 48821], axis="columns").to_parquet(tmp_path / "flow.parquet")
    assert _read_flow(tmp_path / "flow.parquet").station.values.tolist() == ["48820", "48821"]
    stations = pd.DataFrame({"id": [48821], "name": ["Huế"], "lat": [16.4], "lon": [107]})
    stations.to_parquet(tmp_path / "list.parquet")
    q = _read_flow(tmp_path / "flow.parquet", stations=tmp_path / "list.parquet")
    assert q.station.values.tolist() == ["48821"]
    assert q.lon.values.tolist() == [107]


def test_parquet_errors_name_the_file(tmp_path: Path, flow: pd.DataFrame) -> None:
    path = tmp_path / "flow.parquet"
    flow.to_parquet(path)
    path.write_bytes(path.read_bytes()[:900])
    with pytest.raises(ValueError, match=r"^flow\.parquet: cannot be read as Parquet"):
        _read_flow(path)
    flow.reset_index(names="time").to_parquet(path)
    with pytest.raises(ValueError, match=r"^flow\.parquet: missing column 'date'"):
        _read_flow(path)
    with_empty_date = flow.reset_index().assign(date=flow.index.where(flow["B"] < 8))
    with_zone = flow.tz_localize("Asia/Ho_Chi_Minh")
    for wrong in (with_empty_date, with_zone):
        wrong.to_parquet(path)
        with pytest.raises(ValueError, match=r"^flow\.parquet: dates must be"):
            _read_flow(path)
    hours = pd.date_range("2001-01-01", periods=4, freq="h")
    flow.set_axis(hours).to_parquet(path)
    with pytest.raises(ValueError, match=r"^flow\.parquet: expected daily data"):
        _read_flow(path)
    flow.assign(B="dry").to_parquet(path)
    with pytest.raises(ValueError, match=r"^flow\.parquet: B: .*dry"):
        _read_flow(path)
    for wrong in (flow["B"] > 6, flow.index, flow.index - flow.index[0]):
        flow.assign(B=wrong).to_parquet(path)
        with pytest.raises(ValueError, match=r"^flow\.parquet: B: .* not numbers"):
            _read_flow(path)
    pd.concat({"rain": flow}, axis="columns").to_parquet(path)
    with pytest.raises(ValueError, match=r"^flow\.parquet: 2 levels of columns"):
        _read_flow(path)


def _create_grid() -> xr.Dataset:
    days = pd.date_range("2001-01-01", periods=60)
    rain = np.random.default_rng(4).gamma(1, 5, (60, 2, 3)).round(1)
    data = {"tp": (("time", "lat", "lon"), rain.astype("float32"), {"units": "mm"})}
    axes = {"time": days, "lat": [16.0, 16.1], "lon": [107.0, 107.1, 107.2]}
    return xr.Dataset(data, axes)


def _write_store(folder: Path, version: Any, encoding: dict[str, Any]) -> Path:
    grid = _create_grid().chunk(time=20)
    if encoding.get("dtype") == "int16" and "_FillValue" not in encoding:
        grid["tp"] = grid.tp.round().astype("int16")
    options: Any = {"zarr_format": version, "consolidated": False}
    grid.to_zarr(folder / "rain.zarr", encoding={"tp": encoding}, **options)
    return folder / "rain.zarr"


def _get_parts(store: Path) -> list[Path]:
    """Return the files with values of tp, without those that describe it."""
    files = (path for path in (store / "tp").rglob("*") if path.is_file())
    return sorted(path for path in files if path.name[0].isdigit())


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("version", [2, 3])
def test_zarr_equals_netcdf(tmp_path: Path, version: Any) -> None:
    grid = _create_grid().chunk(time=20)
    grid.to_netcdf(tmp_path / "rain.nc", engine="h5netcdf")
    options: Any = {"zarr_format": version, "consolidated": version == 2}
    grid.to_zarr(tmp_path / "rain.zarr", **options)
    with (
        ci.read_zarr(tmp_path / "rain.zarr", pr="tp") as result,
        ci.read_netcdf(tmp_path / "rain.nc", pr="tp") as expected,
    ):
        assert result.pr.chunks is not None
        xr.testing.assert_identical(result.load(), expected.load())


def test_zarr_store_for_each_variable(tmp_path: Path) -> None:
    grid = _create_grid().rename(tp="t") * 0 + 25
    grid.t.attrs = {}
    grid["place"] = ("lon", np.array(["Huế", "Đà Nẵng", "Quảng Nam"], dtype=object))
    grid.to_zarr(tmp_path / "low.zarr", consolidated=False)
    (grid[["t"]] + 9).to_zarr(tmp_path / "high.zarr", consolidated=False)
    paths = {"tasmin": tmp_path / "low.zarr", "tasmax": str(tmp_path / "high.zarr")}
    data = ci.read_zarr(paths, tasmin=("t", "degC"), tasmax=("t", "degC"))
    assert set(data.tasmin.values.flat) == {25}
    assert set(data.tasmax.values.flat) == {34}


PACKED = {"dtype": "int16", "scale_factor": 0.1, "_FillValue": -9999}


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    ("version", "encoding"), [(2, {}), (3, {}), (2, PACKED), (3, {"dtype": "float64"})]
)
def test_days_of_an_absent_part_are_missing(
    tmp_path: Path, version: Any, encoding: dict[str, Any]
) -> None:
    store = _write_store(tmp_path, version, encoding)
    _get_parts(store)[1].unlink()
    pr = ci.read_zarr(store, pr="tp").pr
    assert pr.isnull().all(("lat", "lon")).sum() == 20


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    ("version", "encoding", "value"),
    [
        (3, PACKED, "0"),
        (3, PACKED | {"add_offset": 16.5}, "16.5"),
        (3, {"dtype": "int16"}, "0"),
        (2, {"dtype": "int16"}, "0"),
    ],
)
def test_absent_parts_that_read_as_a_number_give_a_warning(
    tmp_path: Path, version: Any, encoding: dict[str, Any], value: str
) -> None:
    store = _write_store(tmp_path, version, encoding)
    ci.read_zarr(store, pr="tp")
    for part in _get_parts(store)[1:]:
        part.unlink()
    message = rf"rain\.zarr: 2 of 3 parts of 'tp' are absent and read as {value};"
    with pytest.warns(UserWarning, match=message) as warnings:
        ci.read_zarr(store, pr="tp")
    assert [warning.filename for warning in warnings] == [__file__]


def test_zarr_errors_name_the_store(tmp_path: Path) -> None:
    for path in (tmp_path / "rain.zarr", tmp_path / "file.zarr"):
        (tmp_path / "file.zarr").touch()
        with pytest.raises(FileNotFoundError, match=rf"^No such Zarr store: .*{path.name}$"):
            ci.read_zarr(path, pr="tp")
    (tmp_path / "empty.zarr").mkdir()
    with pytest.raises(ValueError, match=r"^empty\.zarr: cannot be read as Zarr: "):
        ci.read_zarr(tmp_path / "empty.zarr", pr="tp")
    _create_grid().to_zarr(tmp_path / "rain.zarr", consolidated=False)
    with pytest.raises(ValueError, match=r"^rain\.zarr: missing variable 'pr'"):
        ci.read_zarr(tmp_path / "rain.zarr", pr="pr")
    with pytest.raises(IsADirectoryError, match=r"rain\.zarr is a folder; read_zarr"):
        ci.read_netcdf(tmp_path / "rain.zarr", pr="tp")
