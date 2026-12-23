from pathlib import Path

import numpy as np
import pytest
import xarray as xr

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


def test_csv_empty_elevation_is_allowed(csv_config: InputConfig) -> None:
    assert csv_config.path is not None
    (csv_config.path / "stations.csv").write_text(
        "id,name,lat,lon,elev\n007,Huế,16.5,107.6,\n", encoding="utf-8"
    )
    assert np.isnan(read_dataset(csv_config).elev.item())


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
    with pytest.raises(ValueError, match=r"static\.nc.*rain"):
        read_dataset(cfg)


def test_netcdf_duplicate_timestamp_raises(tmp_path: Path) -> None:
    times = np.array(["2001-01-02T12", "2001-01-02T12"], dtype="datetime64[h]")
    cfg = _write_netcdf(tmp_path / "duplicate.nc", times)
    with pytest.raises(ValueError, match=r"(?i)duplicate day 2001-01-02"):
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
        with pytest.raises(ValueError, match="tas"):
            read_dataset(cfg)
        return
    with read_dataset(cfg) as out:
        assert set(out.data_vars) == {"pr", "tas"}
        assert out.tas.dims == ("time", "lat", "lon")
        assert out.tas.chunks is not None
        np.testing.assert_allclose(out.tas, 16.85)


@pytest.mark.parametrize("failure", [False, True])
def test_netcdf_closes_all_sources(
    monkeypatch: pytest.MonkeyPatch, failure: bool
) -> None:
    closed: list[Path] = []

    def open_source(path: Path, **kwargs: object) -> xr.Dataset:
        day = "2001-01-02" if failure and path == Path("b.nc") else "2001-01-01"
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
            "tasmin": VariableConfig(name="T", path=Path("a.nc")),
            "tasmax": VariableConfig(name="T", path=Path("b.nc")),
        },
    )
    if failure:
        with pytest.raises(ValueError, match="tasmax"):
            read_dataset(cfg)
    else:
        with read_dataset(cfg):
            assert not closed
    assert sorted(closed) == [Path("a.nc"), Path("b.nc")]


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
        ("date,A\n2001-01-01,44,01\n2001-01-02,4,5\n", "more fields"),
    ],
)
def test_wrong_wide_csv_raises(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        read_dataset(_write_wide_csv(tmp_path, text))


def test_impossible_discharge_names_station_and_day(tmp_path: Path) -> None:
    text = "date,A,B\n2001-01-01,1,2\n2001-01-02,1,6660609\n"
    with pytest.raises(ValueError, match="stations B, first on 2001-01-02"):
        read_dataset(_write_wide_csv(tmp_path, text))
