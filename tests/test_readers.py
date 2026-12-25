from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

import climate_indicate as ci
from climate_indicate.config import InputConfig, VariableConfig, VariableName
from climate_indicate.readers import read_dataset


@pytest.fixture
def csv_config(tmp_path: Path) -> InputConfig:
    metadata = tmp_path / "stations.csv"
    metadata.write_text(
        "id,name,lat,lon,elev\n007,Huế,16.5,107.6,10\nST02,Hà Nội,21,105.8,5\n",
        encoding="utf-8-sig",
    )
    (tmp_path / "007.csv").write_text(
        "date,rain\n2001-01-03,3\n2001-01-01,1\n2001-01-04,4\n2001-01-05,5\n",
        encoding="utf-8-sig",
    )
    (tmp_path / "ST02.csv").write_text(
        "date,rain\n2001-01-02,2\n2001-01-03,4\n", encoding="utf-8-sig"
    )
    return InputConfig(
        format="csv",
        path=tmp_path,
        metadata=metadata,
        variables={"pr": VariableConfig(name="rain", units="mm/day")},
    )


def test_csv_keeps_ids_and_coordinates(csv_config: InputConfig) -> None:
    pr = read_dataset(csv_config)["pr"]
    assert pr.dims == ("time", "station")
    assert pr.attrs["units"] == "mm d-1"
    assert pr.station.values.tolist() == ["007", "ST02"]
    assert pr["name"].values.tolist() == ["Huế", "Hà Nội"]
    assert pr.lat.values.tolist() == [16.5, 21.0]
    assert pr.lon.values.tolist() == [107.6, 105.8]
    assert pr.elev.values.tolist() == [10, 5]


def test_csv_without_elevation(csv_config: InputConfig) -> None:
    assert csv_config.path is not None
    (csv_config.path / "stations.csv").write_text(
        "id,name,lat,lon\n007,Huế,16.5,107.6\n", encoding="utf-8"
    )
    pr = read_dataset(csv_config)["pr"]
    assert pr.station.values.tolist() == ["007"]
    assert "elev" not in pr.coords


@pytest.mark.parametrize("coords", [",107.6", "16.5,"])
def test_csv_empty_coordinate_raises(csv_config: InputConfig, coords: str) -> None:
    assert csv_config.path is not None
    (csv_config.path / "stations.csv").write_text(
        f"id,name,lat,lon,elev\n007,Huế,{coords},10\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"stations\.csv"):
        read_dataset(csv_config)


def test_stations_can_miss_other_days(tmp_path: Path) -> None:
    for station, days in (("A", (1, 2, 3, 5)), ("B", (1, 2, 3, 7))):
        rows = "".join(f"2001-01-{day:02d},{day}\n" for day in days)
        (tmp_path / f"{station}.csv").write_text(f"date,rain\n{rows}", encoding="utf-8")
    stations = tmp_path / "list.csv"
    stations.write_text("id,name,lat,lon\nA,a,16,107\nB,b,16,107\n", encoding="utf-8")
    pr = ci.read_stations(tmp_path, stations, pr=("rain", "mm d-1")).pr
    nan = np.nan
    expected = [[1, 2, 3, nan, 5, nan, nan], [1, 2, 3, nan, nan, nan, 7]]
    np.testing.assert_array_equal(pr.transpose().values, expected)


def test_csv_name_and_elevation_can_be_empty(csv_config: InputConfig) -> None:
    assert csv_config.path is not None
    (csv_config.path / "stations.csv").write_text(
        "id,name,lat,lon,elev\n007,,16.5,107.6,\n", encoding="utf-8"
    )
    data = read_dataset(csv_config)
    assert np.isnan(data.elev.item())
    assert data["name"].item() == ""


@pytest.mark.parametrize("second", ["", "007"])
def test_csv_station_list_needs_different_ids(csv_config: InputConfig, second: str) -> None:
    assert csv_config.path is not None
    (csv_config.path / "stations.csv").write_text(
        f"id,name,lat,lon\n007,Huế,16.5,107.6\n{second},Ba,13,109\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"^stations\.csv: missing or duplicate station ID"):
        read_dataset(csv_config)


@pytest.mark.parametrize("column", ["id", "name", "lat", "lon"])
def test_csv_missing_metadata_column_raises(
    csv_config: InputConfig, column: str
) -> None:
    row = {"id": "007", "name": "Huế", "lat": "16.5", "lon": "107.6"}
    del row[column]
    assert csv_config.path is not None
    (csv_config.path / "stations.csv").write_text(
        f"{','.join(row)}\n{','.join(row.values())}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=rf"stations\.csv.*\b{column}\b"):
        read_dataset(csv_config)


@pytest.mark.parametrize("contents", ["", "id,name,lat,lon,elev\n"])
def test_csv_empty_metadata_raises(csv_config: InputConfig, contents: str) -> None:
    assert csv_config.path is not None
    (csv_config.path / "stations.csv").write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=r"stations\.csv.*no stations"):
        read_dataset(csv_config)


def test_csv_nonnumeric_coordinate_raises(csv_config: InputConfig) -> None:
    assert csv_config.path is not None
    (csv_config.path / "stations.csv").write_text(
        "id,name,lat,lon,elev\n007,Huế,16.5,107.6,abc\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"stations\.csv.*elev"):
        read_dataset(csv_config)


def test_csv_aligns_different_periods(csv_config: InputConfig) -> None:
    pr = read_dataset(csv_config)["pr"]
    np.testing.assert_equal(
        pr.values, [[1, np.nan], [np.nan, 2], [3, 4], [4, np.nan], [5, np.nan]]
    )


def test_csv_monthly_station_raises(csv_config: InputConfig) -> None:
    assert csv_config.path is not None
    (csv_config.path / "ST02.csv").write_text(
        "date,rain\n2001-03-01,3\n2001-02-01,2\n2001-01-01,1\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="daily data"):
        read_dataset(csv_config)


def test_csv_missing_station_file_raises(csv_config: InputConfig) -> None:
    assert csv_config.path is not None
    (csv_config.path / "ST02.csv").unlink()
    with pytest.raises(FileNotFoundError, match="ST02"):
        read_dataset(csv_config)


@pytest.mark.parametrize(
    ("contents", "column"), [("rain\n1\n", "date"), ("date\n2001-01-01\n", "rain")]
)
def test_csv_missing_station_column_raises(
    csv_config: InputConfig, contents: str, column: str
) -> None:
    assert csv_config.path is not None
    (csv_config.path / "007.csv").write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=rf"007\.csv.*\b{column}\b"):
        read_dataset(csv_config)


def test_csv_compact_iso_date(csv_config: InputConfig) -> None:
    assert csv_config.path is not None
    (csv_config.path / "007.csv").write_text(
        "date,rain\n20010101,1\n", encoding="utf-8"
    )
    pr = read_dataset(csv_config)["pr"]
    assert pr.time.values[0] == np.datetime64("2001-01-01")
    assert pr.sel(station="007", time="2001-01-01").item() == 1


@pytest.mark.parametrize(
    "date", ["01/02/2001", "2001-01", "2001", "2001-01-01T23:00:00", "", "2001-02-29"]
)
def test_csv_invalid_date_raises(csv_config: InputConfig, date: str) -> None:
    assert csv_config.path is not None
    (csv_config.path / "007.csv").write_text(f"date,rain\n{date},1\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"007\.csv.*dates must be YYYY-MM-DD"):
        read_dataset(csv_config)


def test_csv_duplicate_date_raises(csv_config: InputConfig) -> None:
    assert csv_config.path is not None
    (csv_config.path / "007.csv").write_text(
        "date,rain\n2001-01-01,1\n2001-01-01,2\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"007\.csv.*2001-01-01"):
        read_dataset(csv_config)


@pytest.mark.parametrize("value", ["abc", "True"])
def test_csv_text_value_raises(csv_config: InputConfig, value: str) -> None:
    assert csv_config.path is not None
    path = csv_config.path / "007.csv"
    path.write_text(f"date,rain\n2001-01-01,{value}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"007\.csv"):
        read_dataset(csv_config)
    path.write_text("date,rain\n2001-01-01,\n", encoding="utf-8")
    assert np.isnan(read_dataset(csv_config)["pr"].sel(station="007").values[0])


def test_csv_empty_station_raises(csv_config: InputConfig) -> None:
    assert csv_config.path is not None
    (csv_config.path / "007.csv").write_text("date,rain\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"007\.csv.*no days"):
        read_dataset(csv_config)


def _write_netcdf(path: Path, times: xr.CFTimeIndex | np.ndarray) -> InputConfig:
    rain = xr.DataArray(
        np.arange(2 * len(times), dtype=float).reshape(2, len(times), 1),
        dims=("lat", "time", "lon"),
        coords={"lat": [10, 20], "time": times, "lon": [105]},
        name="rain",
        attrs={"units": "mm d-1"},
    )
    rain.to_netcdf(path, engine="h5netcdf")
    return InputConfig(
        format="netcdf", path=path, variables={"pr": VariableConfig(name="rain")}
    )


def test_netcdf_noon_timestamps_match_midnight(tmp_path: Path) -> None:
    dates = np.array(
        ["2001-01-03", "2001-01-01", "2001-01-04", "2001-01-05"], dtype="datetime64[h]"
    )
    midnight = _write_netcdf(tmp_path / "midnight.nc", dates)
    noon = _write_netcdf(tmp_path / "noon.nc", dates + np.timedelta64(12, "h"))
    with read_dataset(midnight) as expected, read_dataset(noon) as out:
        xr.testing.assert_identical(out, expected)
        assert out["pr"].dims == ("time", "lat", "lon")
        np.testing.assert_equal(out["pr"].values[:, 0, 0], [1, np.nan, 0, 2, 3])
        assert (out.time.dt.hour == 0).all()


@pytest.mark.parametrize("periods", [1, 2])
def test_netcdf_noleap_calendar_kept(tmp_path: Path, periods: int) -> None:
    times = xr.date_range(
        "2000-02-28", periods=periods, calendar="noleap", use_cftime=True
    )
    with read_dataset(_write_netcdf(tmp_path / "noleap.nc", times)) as out:
        assert out["pr"].time.dt.calendar == "noleap"
        assert out.time.dt.day.values.tolist() == [28, 1][:periods]


def test_netcdf_is_lazy(tmp_path: Path) -> None:
    days = np.array(["2001-01-01", "2001-01-02"], dtype="datetime64[D]")
    with read_dataset(_write_netcdf(tmp_path / "daily.nc", days)) as out:
        assert out["pr"].chunks is not None


def test_netcdf_hourly_input_raises(tmp_path: Path) -> None:
    hours = np.array(["2001-01-02T00", "2001-01-01T23"], dtype="datetime64[h]")
    cfg = _write_netcdf(tmp_path / "hourly.nc", hours)
    with pytest.raises(ValueError, match="daily data"):
        read_dataset(cfg)


def test_netcdf_monthly_input_raises(tmp_path: Path) -> None:
    times = xr.date_range("2001-01-01", periods=3, freq="MS", calendar="360_day")
    cfg = _write_netcdf(tmp_path / "monthly.nc", times[::-1])
    with pytest.raises(ValueError, match="daily data"):
        read_dataset(cfg)


def test_netcdf_variable_without_time_raises(tmp_path: Path) -> None:
    path = tmp_path / "static.nc"
    xr.Dataset({"rain": ("lat", [1.0])}, coords={"time": [0]}).to_netcdf(
        path, engine="h5netcdf"
    )
    cfg = InputConfig(
        format="netcdf", path=path, variables={"pr": VariableConfig(name="rain")}
    )
    with pytest.raises(ValueError, match=r"static\.nc: pr: no dimension 'time'"):
        read_dataset(cfg)


def test_netcdf_duplicate_timestamp_raises(tmp_path: Path) -> None:
    times = np.array(["2001-01-02T12", "2001-01-02T12"], dtype="datetime64[h]")
    cfg = _write_netcdf(tmp_path / "duplicate.nc", times)
    with pytest.raises(ValueError, match="more than one value on 2001-01-02"):
        read_dataset(cfg)


def test_netcdf_missing_variable_raises(tmp_path: Path) -> None:
    times = np.array(["2001-01-01"], dtype="datetime64[D]")
    cfg = _write_netcdf(tmp_path / "daily.nc", times)
    cfg.variables["pr"].name = "precip"
    with pytest.raises(ValueError, match=r"daily\.nc.*precip"):
        read_dataset(cfg)


def test_netcdf_empty_time_raises(tmp_path: Path) -> None:
    cfg = _write_netcdf(tmp_path / "empty.nc", np.array([], dtype="datetime64[ns]"))
    with pytest.raises(ValueError, match="no days"):
        read_dataset(cfg)


def test_csv_multiple_variables(csv_config: InputConfig, tmp_path: Path) -> None:
    csv_config.variables["tasmax"] = VariableConfig(name="T", units="K")
    (tmp_path / "007.csv").write_text("date,rain,T,unused\n2001-01-01,1,290,bad\n")
    (tmp_path / "ST02.csv").write_text("date,rain,T\n2001-01-02,2,291\n")
    with read_dataset(csv_config) as out:
        assert set(out.data_vars) == {"pr", "tasmax"}
        assert out.tasmax.dims == ("time", "station")
        np.testing.assert_allclose(out.tasmax, [[16.85, np.nan], [np.nan, 17.85]])
        np.testing.assert_equal(out.pr.values, [[1, np.nan], [np.nan, 2]])


@pytest.mark.parametrize(
    ("key", "units", "bad"), [("tas", "degC", 290), ("hurs", "%", 106)]
)
def test_csv_range_error_names_station(
    csv_config: InputConfig, tmp_path: Path, key: VariableName, units: str, bad: int
) -> None:
    csv_config.variables = {key: VariableConfig(name="rain", units=units)}
    (tmp_path / "ST02.csv").write_text(f"date,rain\n2001-01-02,{bad}\n")
    with pytest.raises(ValueError, match=rf"{key}.*ST02") as error:
        read_dataset(csv_config)
    assert "007" not in str(error.value)


@pytest.mark.parametrize("difference", [None, "time", "gap", "lat", "dimension"])
def test_netcdf_two_files_require_same_days_and_cells(
    tmp_path: Path, difference: str | None
) -> None:
    days = np.arange("2001-01-01", "2001-01-06", dtype="datetime64[D]")
    cfg = _write_netcdf(tmp_path / "rain.nc", days)
    if difference == "time":
        days = days + np.timedelta64(1, "D")
    elif difference == "gap":
        days = np.delete(days, 2)
    temp = xr.DataArray(
        np.full((len(days), 2, 1), 290.0),
        dims=("time", "lat", "lon"),
        coords={
            "lat": [10, 21 if difference == "lat" else 20],
            "time": days,
            "lon": [105],
        },
        attrs={"units": "var_unit"},
        name="T",
    )
    if difference == "dimension":
        temp = temp.rename(lat="y")
    path = tmp_path / "temp.nc"
    temp.to_netcdf(path, engine="h5netcdf")
    cfg.variables["tas"] = VariableConfig(name="T", path=path, units="K")
    if difference is not None:
        detail = {"dimension": "matching dimensions", "lat": "cells .*'lat'"}
        with pytest.raises(ValueError, match=f"tas: .*{detail.get(difference, 'time')}"):
            read_dataset(cfg)
        return
    with read_dataset(cfg) as out:
        assert set(out.data_vars) == {"pr", "tas"}
        assert out.tas.dims == ("time", "lat", "lon")
        assert out.tas.chunks is not None
        np.testing.assert_allclose(out.tas, 16.85)


@pytest.mark.parametrize("failure", [False, True])
def test_netcdf_closes_all_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: bool
) -> None:
    closed: list[Path] = []
    first, second = tmp_path / "a.nc", tmp_path / "b.nc"
    first.touch()
    second.touch()

    def open_source(path: Path, **kwargs: object) -> xr.Dataset:
        day = "2001-01-02" if failure and path == second else "2001-01-01"
        source = xr.Dataset(
            {"T": ("time", [290.0], {"units": "K"})},
            coords={"time": [np.datetime64(day)]},
        )
        source.set_close(lambda: closed.append(path))
        return source

    monkeypatch.setattr(xr, "open_dataset", open_source)
    cfg = InputConfig(
        format="netcdf",
        variables={
            "tasmin": VariableConfig(name="T", path=first),
            "tasmax": VariableConfig(name="T", path=second),
        },
    )
    if failure:
        with pytest.raises(ValueError, match="tasmax"):
            read_dataset(cfg)
    else:
        with read_dataset(cfg):
            assert not closed
    assert sorted(closed) == [first, second]


def test_curvilinear_grids_with_different_names_are_compared(tmp_path: Path) -> None:
    lat = np.array([[10.0, 20.0]])
    for name, coordinate, cells in (
        ("tasmin", "lat", lat),
        ("tasmax", "latitude", lat[:, ::-1]),
    ):
        xr.Dataset(
            {name: (("time", "y", "x"), np.full((3, 1, 2), 20.0), {"units": "degC"})},
            coords={
                "time": xr.date_range("2001-01-01", periods=3),
                coordinate: (("y", "x"), cells),
            },
        ).to_netcdf(tmp_path / f"{name}.nc", engine="h5netcdf")
    cfg = InputConfig.model_validate(
        {
            "format": "netcdf",
            "variables": {
                name: {"name": name, "path": tmp_path / f"{name}.nc"}
                for name in ("tasmin", "tasmax")
            },
        }
    )
    with pytest.raises(ValueError, match="tasmax"):
        read_dataset(cfg)


def test_hourly_vpd_is_converted_and_checked(tmp_path: Path) -> None:
    path = tmp_path / "vpd.nc"
    cfg = InputConfig.model_validate(
        {
            "format": "netcdf",
            "path": path,
            "variables": {"vpd_hourly": {"name": "vpd"}},
        }
    )
    data = xr.Dataset(
        {"vpd": ("time", [5.0, 25.0], {"units": "hPa"})},
        coords={"time": xr.date_range("2001-01-01", periods=2)},
    )
    data.to_netcdf(path, engine="h5netcdf")
    with read_dataset(cfg) as result:
        np.testing.assert_allclose(result.vpd_hourly, [0.5, 2.5])
        assert result.vpd_hourly.attrs["units"] == "kPa"
    data.vpd.attrs["units"] = "kPa"
    data.to_netcdf(path, engine="h5netcdf")
    with pytest.raises(ValueError, match="vpd_hourly outside 0 to 20 kPa"):
        read_dataset(cfg)


def _write_wide_csv(folder: Path, text: str, **changes: Path) -> InputConfig:
    path = folder / "flow.csv"
    path.write_text(text, encoding="utf-8")
    q = VariableConfig(name="q", units="m3/s")
    return InputConfig(format="csv", path=path, variables={"q": q}, **changes)


WIDE = '"date","007","B"\n"20010103",3,NA\n"20010101",1,10\n"20010102",,20\n'


def test_one_csv_with_a_column_per_station(tmp_path: Path) -> None:
    q = read_dataset(_write_wide_csv(tmp_path, WIDE))["q"]
    assert q.dims == ("time", "station")
    assert q.attrs["units"] == "m3 s-1"
    assert q.station.values.tolist() == ["007", "B"]
    np.testing.assert_array_equal(q, [[1, 10], [np.nan, 20], [3, np.nan]])


def test_station_may_be_called_na(tmp_path: Path) -> None:
    q = read_dataset(_write_wide_csv(tmp_path, "date,NA\n2001-01-01,1\n"))["q"]
    assert q.station.values.tolist() == ["NA"]


def test_metadata_chooses_station_columns(tmp_path: Path) -> None:
    metadata = tmp_path / "stations.csv"
    metadata.write_text("id,name,lat,lon\nB,Ba,13,109\n", encoding="utf-8")
    q = read_dataset(_write_wide_csv(tmp_path, WIDE, metadata=metadata))["q"]
    assert q.station.values.tolist() == ["B"]
    assert q.lat.values.tolist() == [13]
    # The date column is not a station either.
    for station in ("C", "date"):
        text = f"id,name,lat,lon\n{station},Ca,13,109\n"
        metadata.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=f"no column for station '{station}'"):
            read_dataset(_write_wide_csv(tmp_path, WIDE, metadata=metadata))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("date,A,A\n2001-01-01,1,2\n", "duplicate station ID"),
        ("date,A,\n2001-01-01,1,2\n", "missing or duplicate station ID"),
        ("day,A\n2001-01-01,1\n", "missing column 'date'"),
        ("date\n2001-01-01\n", "no stations"),
        ("date,A\n2001-01-01,x\n", "flow.csv: A"),
        ("date,A,B\n2001-01-01,1,2\n2001-01-02,44,01,3\n", "flow.csv: .*line 3"),
        ("date,A\n2001-01-01,44,01\n2001-01-02,4,5\n", "flow.csv: .*line 2"),
    ],
)
def test_wrong_wide_csv_raises(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        read_dataset(_write_wide_csv(tmp_path, text))


def test_impossible_discharge_names_station_and_day(tmp_path: Path) -> None:
    text = "date,A,B\n2001-01-01,1,2\n2001-01-02,1,6660609\n"
    with pytest.raises(ValueError, match="stations B, first on 2001-01-02"):
        read_dataset(_write_wide_csv(tmp_path, text))


def test_grids_with_coordinates_of_unknown_names_are_rejected(tmp_path: Path) -> None:
    files = {"tasmin": tmp_path / "low.nc", "tasmax": tmp_path / "high.nc"}
    time = xr.date_range("2001-01-01", periods=3)
    for (name, path), latitude in zip(files.items(), ("lat", "nav_lat"), strict=True):
        cells = [10.0, 20.0] if name == "tasmin" else [20.0, 10.0]
        xr.Dataset(
            {name: (("time", "x"), np.full((3, 2), 20.0), {"units": "degC"})},
            {"time": time, latitude: ("x", cells)},
        ).to_netcdf(path, engine="h5netcdf")
    with pytest.raises(ValueError, match="lat and nav_lat.*same names"):
        ci.read_netcdf(files, tasmin="tasmin", tasmax="tasmax")


@pytest.mark.parametrize("has_axes", [True, False])
def test_files_in_32_and_64_bits_are_one_grid(tmp_path: Path, has_axes: bool) -> None:
    files = {"tasmin": tmp_path / "low.nc", "tasmax": tmp_path / "high.nc"}
    for kind, (name, path) in zip(("f8", "f4"), files.items(), strict=True):
        grid = _create_grid("degC").rename(tp=name)
        grid = grid.assign_coords(lat=grid.lat.astype(kind), lon=grid.lon.astype(kind))
        if not has_axes:
            grid = grid.rename_dims(lat="y", lon="x").drop_indexes(["lat", "lon"])
        grid.to_netcdf(path, engine="h5netcdf")
    with ci.read_netcdf(files, tasmin="tasmin", tasmax="tasmax") as result:
        assert result.lat.values.tolist() == [16.0, 16.1]
        assert result.lon.values.tolist() == [107.0, 107.1]
        assert ci.calculate_dtr(result.tasmin, result.tasmax).dtr.sizes["time"] == 1


def _create_grid(units: str = "mm") -> xr.Dataset:
    rain = np.arange(12.0, dtype="float32").reshape(3, 2, 2)
    return xr.Dataset(
        {"tp": (("time", "lat", "lon"), rain, {"units": units})},
        {"time": xr.date_range("2001-01-01", periods=3), "lat": [16.0, 16.1], "lon": [107.0, 107.1]},
    )  # fmt: skip


@pytest.mark.parametrize("layout", ["NETCDF3_CLASSIC", "NETCDF3_64BIT"])
def test_netcdf3_equals_netcdf4(tmp_path: Path, layout: Any) -> None:
    old, new = tmp_path / "old.nc", tmp_path / "new.nc"
    _create_grid().to_netcdf(old, engine="scipy", format=layout)
    _create_grid().to_netcdf(new, engine="h5netcdf")
    with ci.read_netcdf(old, pr="tp") as first, ci.read_netcdf(new, pr="tp") as second:
        assert first.pr.chunks is not None
        xr.testing.assert_identical(first.load(), second.load())
    # Windows refuses to delete a file that is still open.
    old.unlink()


def test_netcdf3_with_text_is_read(tmp_path: Path) -> None:
    path = tmp_path / "text.nc"
    grid = _create_grid().assign_coords(name=("lat", ["Hu\u1ebf", "A"]))
    grid.assign(expver=("time", ["0001"] * 3)).to_netcdf(path, engine="scipy")
    with ci.read_netcdf(path, pr="tp") as result:
        assert result.pr.chunks is not None
        assert result.pr["name"].values.tolist() == ["Hu\u1ebf", "A"]
        assert result.pr.sum() == 66
    path.unlink()


def test_time_axis_of_new_era5_files(tmp_path: Path) -> None:
    path = tmp_path / "era5.nc"
    grid = _create_grid("m")
    grid.tp.values /= 1000
    grid.rename(time="valid_time").assign_coords(number=0).to_netcdf(path, engine="h5netcdf")
    with ci.read_netcdf(path, pr="tp") as result:
        assert result.pr.dims == ("time", "lat", "lon")
        np.testing.assert_allclose(result.pr[0], [[0, 1], [2, 3]])


@pytest.mark.parametrize("time", [None, [0, 1, 2]])
def test_time_without_dates_is_rejected(tmp_path: Path, time: list[int] | None) -> None:
    path = tmp_path / "steps.nc"
    grid = _create_grid().drop_vars("time")
    if time is not None:
        grid = grid.assign_coords(time=time)
    grid.to_netcdf(path, engine="h5netcdf")
    with pytest.raises(ValueError, match=r"steps\.nc: pr: no dates on the time axis"):
        ci.read_netcdf(path, pr="tp")


def _read_rain(folder: Path, column: str = "rain") -> xr.Dataset:
    return ci.read_stations(folder, folder / "stations.csv", pr=(column, "mm"))


def _write_station(folder: Path, text: str) -> None:
    (folder / "stations.csv").write_text("id,name,lat,lon\nA,a,16,107\n", encoding="utf-8")
    (folder / "A.csv").write_text(text, encoding="utf-8")


def test_csv_with_two_columns_of_one_name_is_rejected(tmp_path: Path) -> None:
    _write_station(tmp_path, "date,rain,rain,note,note\n2001-01-01,1,99,a,b\n")
    with pytest.raises(ValueError, match=r"A\.csv: more than one column 'rain'"):
        _read_rain(tmp_path)
    with pytest.raises(ValueError, match=r"A\.csv: missing column 'rain\.1'"):
        _read_rain(tmp_path, "rain.1")
    # Columns that are not read may share a name.
    _write_station(tmp_path, "date,rain,note,note\n2001-01-01,1,a,b\n")
    assert _read_rain(tmp_path).pr.item() == 1
    (tmp_path / "stations.csv").write_text("id,name,lat,lat,lon\nA,a,16,17,107\n")
    with pytest.raises(ValueError, match=r"stations\.csv: more than one column 'lat'"):
        _read_rain(tmp_path)


def test_date_is_not_a_rain_column(tmp_path: Path) -> None:
    _write_station(tmp_path, "date,rain\n20010101,1\n20010102,2\n")
    with pytest.raises(ValueError, match=r"A\.csv: column 'date' holds the days"):
        ci.read_stations(tmp_path, tmp_path / "stations.csv", pr=("date", "mg m-2"))


@pytest.mark.parametrize("name", ["A.csv", "stations.csv"])
def test_csv_that_is_not_utf8_is_named(tmp_path: Path, name: str) -> None:
    _write_station(tmp_path, "date,rain\n2001-01-01,1\n")
    text = (tmp_path / name).read_text(encoding="utf-8").replace("a", "\xe0")
    (tmp_path / name).write_text(text, encoding="latin-1")
    with pytest.raises(ValueError, match=rf"^{name}: .*UTF-8"):
        _read_rain(tmp_path)


def test_empty_station_table_is_named(tmp_path: Path) -> None:
    path = tmp_path / "flow.csv"
    path.touch()
    with pytest.raises(ValueError, match=r"flow\.csv: no stations"):
        ci.read_station_table(path, "q", "m3 s-1")


@pytest.mark.parametrize("engine", ["scipy", "h5netcdf"])
def test_cut_netcdf_file_is_named(tmp_path: Path, engine: Any) -> None:
    path = tmp_path / "cut.nc"
    _create_grid().to_netcdf(path, engine=engine)
    content = path.read_bytes()
    for size in (len(content) - 8, len(content) // 2, 100):
        path.write_bytes(content[:size])
        with pytest.raises(ValueError, match=r"^cut\.nc: cannot be read as NetCDF"):
            ci.read_netcdf(path, pr="tp")


@pytest.mark.parametrize("text", ["", "date,rain\n2001-01-01,1\n"])
def test_file_that_is_not_netcdf_is_named(tmp_path: Path, text: str) -> None:
    path = tmp_path / "text.nc"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=r"^text\.nc: cannot be read as NetCDF"):
        ci.read_netcdf(path, pr="tp")


def test_missing_variable_is_named_with_those_of_the_file(tmp_path: Path) -> None:
    _create_grid().to_netcdf(tmp_path / "rain.nc", engine="h5netcdf")
    with pytest.raises(ValueError, match=r"^rain\.nc: missing variable 'pr'; it has tp$"):
        ci.read_netcdf(tmp_path / "rain.nc", pr="pr")


def test_missing_netcdf_file_and_folder_are_named(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"^No such file: .*rain\.nc$"):
        ci.read_netcdf(tmp_path / "rain.nc", pr="tp")
    with pytest.raises(IsADirectoryError, match=rf"{tmp_path.name} is a folder"):
        ci.read_netcdf(tmp_path, pr="tp")


def test_netcdf3_file_is_always_read_by_scipy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Where the netCDF4 library is installed, xarray would use it: it reads a cut file
    # without an error, with wrong values.
    engines: list[object] = []
    open_dataset = xr.open_dataset

    def _record(path: Path, **options: Any) -> xr.Dataset:
        engines.append(options.get("engine"))
        return open_dataset(path, **options)

    monkeypatch.setattr(xr, "open_dataset", _record)
    path = tmp_path / "rain.nc"
    grid = _create_grid().assign(expver=("time", ["0001"] * 3))  # opened twice
    grid.to_netcdf(path, engine="scipy")
    ci.read_netcdf(path, pr="tp").close()
    assert engines == ["scipy", "scipy"]
