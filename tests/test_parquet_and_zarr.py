"""Parquet files of stations and Zarr stores of grids."""

from decimal import Decimal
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
        lambda days: days.to_series().astype("timestamp[us][pyarrow]").array,
    ],
    ids=["index", "datetime", "noon", "date", "text", "integer", "pyarrow"],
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


@pytest.mark.parametrize(
    "convert",
    [
        lambda flow: flow.astype("float32"),
        lambda flow: flow.astype("Float64"),
        lambda flow: flow.astype("double[pyarrow]"),
        lambda flow: flow.map(lambda value: "NA" if np.isnan(value) else str(value)),
        lambda flow: flow.map(lambda value: "" if np.isnan(value) else str(value)).astype("category"),
        lambda flow: flow.map(lambda value: None if np.isnan(value) else Decimal(value)),
        lambda flow: flow.assign(B=None),
        lambda flow: flow.assign(B=pd.Series([None] * 4, flow.index, "null[pyarrow]")),
    ],
    ids=["float32", "nullable", "pyarrow", "text", "category", "decimal", "empty", "null"],
)
def test_columns_of_any_number_type_are_read(
    tmp_path: Path, flow: pd.DataFrame, convert: Any
) -> None:
    table = convert(flow)
    table.to_csv(tmp_path / "flow.csv")
    table.to_parquet(tmp_path / "flow.parquet")
    result = _read_flow(tmp_path / "flow.parquet")
    xr.testing.assert_identical(result, _read_flow(tmp_path / "flow.csv"))
    np.testing.assert_array_equal(result.sel(station="007"), [1.5, np.nan, 3, np.nan, 4])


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
    pd.concat([stations, stations.assign(id=None)]).to_parquet(tmp_path / "list.parquet")
    with pytest.raises(ValueError, match=r"^list\.parquet: missing or duplicate station ID"):
        _read_flow(tmp_path / "flow.parquet", stations=tmp_path / "list.parquet")


def test_empty_cells_of_a_parquet_list_read_as_in_csv(tmp_path: Path, flow: pd.DataFrame) -> None:
    flow.to_parquet(tmp_path / "flow.parquet")
    stations = pd.DataFrame(
        {
            "id": ["007", "B"],
            "name": ["Hue", None],
            "lat": pd.array([16, 13], dtype="Int64"),
            "lon": [107.5, 109],
            "elev": pd.array([None, 5], dtype="Int64"),
        }
    )
    results = []
    for kind in ("csv", "parquet"):
        path = tmp_path / f"list.{kind}"
        getattr(stations, f"to_{kind}")(path, index=False)
        results.append(_read_flow(tmp_path / "flow.parquet", stations=path))
    xr.testing.assert_identical(*results)
    assert results[1]["name"].values.tolist() == ["Hue", ""]
    assert {results[1][name].dtype for name in ("lat", "lon", "elev")} == {np.dtype(float)}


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
    with pytest.raises(ValueError, match=r"^flow\.parquet: .* more than one value on 2001-01-01"):
        _read_flow(path)
    flow.assign(B="dry").to_parquet(path)
    with pytest.raises(ValueError, match=r"^flow\.parquet: B: .*dry"):
        _read_flow(path)
    flags = pd.Series([True, None, False, True], flow.index, object)
    dates = flow.index.to_series()
    for wrong in (flow["B"] > 6, flags, flags.astype("category"), dates, dates - dates.iloc[0]):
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


def _get_parts(store: Path, name: str = "tp") -> list[Path]:
    """Return the files with values of an array, without those that describe it."""
    files = (path for path in (store / name).rglob("*") if path.is_file())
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


def test_absent_part_of_unsigned_numbers_gives_a_warning(tmp_path: Path) -> None:
    attrs = {"units": "mm", "_Unsigned": "true", "missing_value": np.int16(-1), "scale_factor": 0.01}
    grid = _create_grid().round().astype("int16")
    grid.tp.attrs = attrs
    encoding = {"tp": {"chunks": (20, 2, 3), "fill_value": -1}}
    grid.to_zarr(tmp_path / "rain.zarr", zarr_format=3, consolidated=False, encoding=encoding)
    _get_parts(tmp_path / "rain.zarr")[0].unlink()
    with pytest.warns(UserWarning, match=r"absent and read as 655\.35;"):
        ci.read_zarr(tmp_path / "rain.zarr", pr="tp")


@pytest.mark.filterwarnings("error")
def test_parts_of_a_sharded_store_are_counted(tmp_path: Path) -> None:
    grid = _create_grid().round().astype("int16")
    encoding = {"chunks": (8, 2, 3), "shards": (24, 2, 3)}
    store = tmp_path / "rain.zarr"
    grid.to_zarr(store, zarr_format=3, consolidated=False, encoding={"tp": encoding})
    ci.read_zarr(store, pr="tp")  # the last of 3 shards is not full
    _get_parts(store)[0].unlink()
    with pytest.warns(UserWarning, match="1 of 3 parts of 'tp' are absent and read as 0;"):
        ci.read_zarr(store, pr="tp")


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("version", [2, 3])
def test_absent_part_that_reads_as_a_code_is_missing(tmp_path: Path, version: Any) -> None:
    encoding = {"dtype": "int16", "chunks": (20, 2, 3), "missing_value": 0}
    store = tmp_path / "rain.zarr"
    _create_grid().round().clip(1).to_zarr(
        store, zarr_format=version, consolidated=False, encoding={"tp": encoding}
    )
    _get_parts(store)[1].unlink()
    pr = ci.read_zarr(store, pr="tp").pr
    assert pr.isnull().all(("lat", "lon")).sum() == 20


_DAYS = {"units": "days since 2001-01-01"}


def _write_axis(
    store: Path,
    name: str,
    numbers: Any,
    version: Any = 3,
    days: dict[str, str] = _DAYS,
    **encoding: Any,
) -> None:
    """Write rain with one file for each number on one axis."""
    axes = {"time": np.arange(1, 4), "x": np.arange(5.0, 8)} | {name: np.array(numbers)}
    count = len(axes["time"]) * len(axes["x"])
    rain = np.arange(1, 1 + count, dtype="float32") % 3000  # more is refused
    values = rain.reshape(len(axes["time"]), -1), {"units": "mm"}
    # A coordinate without cells is 0 in many files, and Zarr leaves it out.
    places = {"time": ("time", axes["time"], days), "x": axes["x"], "spatial_ref": 0}
    xr.Dataset({"tp": (("time", "x"), *values)}, places).to_zarr(
        store,
        zarr_format=version,
        consolidated=False,
        encoding={name: {"chunks": (1,)} | encoding},
    )


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize(
    ("name", "numbers"),
    [
        ("time", [0, 1, 2, 6, 7]),
        ("time", [-2, -1, 0, 1]),
        ("time", [0]),
        ("x", [0, 1, 2]),
        ("x", [1, 0, -1]),
    ],
)
def test_axis_without_the_file_of_its_zero_is_complete(
    tmp_path: Path, name: str, numbers: list[int], version: Any
) -> None:
    store = tmp_path / "rain.zarr"
    _write_axis(store, name, numbers, version)
    assert len(_get_parts(store, name)) == len(numbers) - 1  # Zarr does not write a 0
    pr = ci.read_zarr(store, pr="tp").pr.dropna("time")
    zero = np.datetime64("2001-01-01") if name == "time" else 0
    unit = np.timedelta64(1, "D") if name == "time" else 1
    np.testing.assert_array_equal((pr[name].values - zero) / unit, numbers)
    np.testing.assert_array_equal(pr.values.ravel(), np.arange(1, pr.size + 1))


@pytest.mark.filterwarnings("error")
def test_steps_rounded_to_32_bits_are_equal(tmp_path: Path) -> None:
    store = tmp_path / "rain.zarr"
    numbers = np.linspace(24, 0, 2401, dtype="float32")  # a grid of 1 km
    _write_axis(store, "x", numbers, chunks=(2400,), fill_value=0.0)
    assert len(_get_parts(store, "x")) == 1  # the second part holds only the 0
    np.testing.assert_array_equal(ci.read_zarr(store, pr="tp").pr.x, numbers)


@pytest.mark.filterwarnings("error::UserWarning")
@pytest.mark.parametrize(
    ("name", "numbers", "lost"),
    [
        ("time", [1, 2, 3], 1),
        ("time", [1, 2, 3], 2),
        ("time", [0, 1, 2], 0),
        ("time", [3, 2, 1], 0),
        ("x", [1, 2, 3], -1),
        ("x", np.array([1, 2, 3], dtype="uint8"), -1),
        ("x", [0.0, 0.1, 0.2], -1),
        ("x", [5.0], 0),
        ("x", np.array(["A", "B"], dtype=object), 0),
    ],
)
def test_axis_that_lost_a_file_is_an_error(
    tmp_path: Path, name: str, numbers: Any, lost: int
) -> None:
    store = tmp_path / "rain.zarr"
    _write_axis(store, name, numbers)
    ci.read_zarr(store, pr="tp")
    _get_parts(store, name)[lost].unlink()
    with pytest.raises(ValueError, match=rf"^rain\.zarr: . of . parts of '{name}' are absent$"):
        ci.read_zarr(store, pr="tp")


@pytest.mark.filterwarnings("error")
def test_change_of_the_hour_is_no_gap(tmp_path: Path) -> None:
    store = tmp_path / "rain.zarr"
    paris = {"units": "hours since 2021-10-30 22:00"}
    _write_axis(store, "time", [0, 25, 49, 73], days=paris)
    assert len(_get_parts(store, "time")) == 3
    assert ci.read_zarr(store, pr="tp").pr.notnull().all()


@pytest.mark.parametrize(
    ("numbers", "days"),
    [
        ([-74, -49, -25, -1], {"units": "hours since 2021-11-03"}),  # midnight in Paris
        (
            [-4321, -2881, -1441, -1],  # one minute before midnight
            {"units": "minutes since 1970-01-01", "calendar": "360_day"},
        ),
    ],
)
def test_last_day_that_moves_to_the_next_gives_a_warning(
    tmp_path: Path, numbers: list[int], days: dict[str, str]
) -> None:
    store = tmp_path / "rain.zarr"
    _write_axis(store, "time", numbers, days=days)
    _get_parts(store, "time")[-1].unlink()
    with pytest.warns(UserWarning, match="1 of 4 parts of 'time' are absent and read as"):
        ci.read_zarr(store, pr="tp")


def test_axis_with_another_fill_value_is_never_complete_without_a_file(tmp_path: Path) -> None:
    store = tmp_path / "rain.zarr"
    _write_axis(store, "x", [16.0, 16.1], version=2, _FillValue=1e20)
    ci.read_zarr(store, pr="tp")
    _get_parts(store, "x")[1].unlink()
    with pytest.raises(ValueError, match=r"^rain\.zarr: 1 of 2 parts of 'x' are absent$"):
        ci.read_zarr(store, pr="tp")


@pytest.mark.parametrize(
    ("name", "numbers", "lost", "value"),
    [
        ("time", [0, 2, 3, 4], None, "2001-01-01"),  # complete, but no one can tell
        ("time", [1, 2, 3, 4], 0, "2001-01-01"),
        ("time", [-5, -4, -3, -2], -1, "2001-01-01"),
        ("x", [1, 2, 3], 0, "0"),
        ("x", [3050, 2050, 1050, 50], -1, "0"),  # near 0, but not 0
    ],
)
def test_zero_beside_a_gap_gives_a_warning(
    tmp_path: Path, name: str, numbers: list[int], lost: int | None, value: str
) -> None:
    store = tmp_path / "rain.zarr"
    _write_axis(store, name, numbers)
    if lost is not None:
        _get_parts(store, name)[lost].unlink()
    message = rf"rain\.zarr: 1 of . parts of '{name}' are absent and read as {value};"
    with pytest.warns(UserWarning, match=message) as warnings:
        ci.read_zarr(store, pr="tp")
    assert [warning.filename for warning in warnings] == [__file__]


@pytest.mark.parametrize("version", [2, 3])
def test_absent_positions_are_an_error(tmp_path: Path, version: Any) -> None:
    grid = _create_grid().isel(lon=0, drop=True).rename(lat="station")
    places = {"station": ["A", "B"], "latitude": ("station", [16.0, 16.1])}
    for name in places:
        store = tmp_path / f"{name}.zarr"
        # One longitude for all, which is 0, so Zarr leaves it out.
        grid.assign_coords(**places, longitude=0).to_zarr(
            store, zarr_format=version, consolidated=False
        )
        assert ci.read_zarr(store, pr="tp").station.values.tolist() == ["A", "B"]
        _get_parts(store, name)[0].unlink()
        with pytest.raises(ValueError, match=f"1 of 1 parts of '{name}' are absent$"):
            ci.read_zarr(store, pr="tp")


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
