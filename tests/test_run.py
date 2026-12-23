"""End-to-end tests for the climate-indicate runner and command-line interface."""

import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from climate_indicate import runner
from climate_indicate.cli import main
from climate_indicate.runner import run

STATIONS = [
    ("007", "Hue", 16.5, 107.6, 10.0),
    ("ST02", "Hanoi", 21.0, 105.8, 5.0),
]


def _make_daily_rain(start: str, end: str, seed: int = 42) -> tuple[pd.DatetimeIndex, np.ndarray]:
    dates = pd.date_range(start, end, freq="D")
    rng = np.random.default_rng(seed)
    values = rng.gamma(2.0, 3.0, size=(len(dates), len(STATIONS))).astype(np.float64)
    return dates, values


def _write_csv_dataset(
    base_dir: Path,
    dates: pd.DatetimeIndex,
    values: np.ndarray,
) -> tuple[Path, Path]:
    weather_dir = base_dir / "weather"
    weather_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = base_dir / "stations.csv"
    metadata_rows = [
        {"id": sid, "name": name, "lat": lat, "lon": lon, "elev": elev}
        for sid, name, lat, lon, elev in STATIONS
    ]
    pd.DataFrame(metadata_rows).to_csv(metadata_path, index=False, encoding="utf-8-sig")
    date_strings = dates.strftime("%Y-%m-%d")
    for idx, (sid, *_rest) in enumerate(STATIONS):
        frame = pd.DataFrame({"date": date_strings, "precip": values[:, idx]})
        frame.to_csv(weather_dir / f"{sid}.csv", index=False, encoding="utf-8-sig")
    return weather_dir, metadata_path


def _write_netcdf_dataset(
    path: Path,
    dates: pd.DatetimeIndex,
    values_mm_day: np.ndarray,
) -> Path:
    flux = (values_mm_day / 86400.0).astype(np.float64)
    da = xr.DataArray(
        flux,
        dims=("time", "station"),
        coords={
            "time": dates,
            "station": [sid for sid, *_rest in STATIONS],
        },
        name="precip",
        attrs={"units": "kg m-2 s-1"},
    )
    da.to_netcdf(path, engine="h5netcdf")
    return path


def _write_yaml(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _csv_config_payload(
    *,
    output_path: str = "results/",
    reference_period: list[int] | None = None,
    indices: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "input": {
            "format": "csv",
            "path": "weather/",
            "metadata": "stations.csv",
            "variables": {"pr": {"name": "precip", "units": "mm d-1"}},
        },
        "year_start_month": 1,
        "indices": indices
        if indices is not None
        else [{"id": "rx5day"}, {"id": "spi", "scales": [1, 3]}],
        "output": {"path": output_path},
    }
    if reference_period is not None:
        payload["reference_period"] = reference_period
    return payload


def _assert_csv_matches_netcdf(
    csv_df: pd.DataFrame,
    nc_ds: xr.Dataset,
    variables: tuple[str, ...],
) -> None:
    nc_times = pd.DatetimeIndex(nc_ds["time"].to_numpy()).strftime("%Y-%m-%d").tolist()
    nc_stations = [str(station) for station in nc_ds["station"].to_numpy().tolist()]
    assert list(dict.fromkeys(csv_df["time"])) == nc_times
    assert list(dict.fromkeys(csv_df["station"])) == nc_stations

    for variable in variables:
        pivoted = csv_df.pivot(index="time", columns="station", values=variable)
        csv_values = pivoted.reindex(index=nc_times, columns=nc_stations).to_numpy(
            dtype=np.float64
        )
        nc_values = nc_ds[variable].to_numpy()
        csv_finite = int(np.isfinite(csv_values).sum())
        nc_finite = int(np.isfinite(nc_values).sum())
        assert csv_finite > 0
        assert csv_finite == nc_finite
        np.testing.assert_allclose(
            csv_values,
            nc_values,
            rtol=0,
            atol=1e-6,
            equal_nan=True,
        )


def test_csv_and_netcdf_agree(tmp_path: Path) -> None:
    dates, values = _make_daily_rain("1981-01-01", "2012-12-31")
    _write_csv_dataset(tmp_path, dates, values)
    _write_netcdf_dataset(tmp_path / "precip.nc", dates, values)
    xr.DataArray(
        np.full_like(values, 0.75),
        dims=("time", "station"),
        coords={"time": dates, "station": [row[0] for row in STATIONS]},
        name="rh",
        attrs={"units": "1"},
    ).to_netcdf(tmp_path / "humidity.nc", engine="h5netcdf")

    csv_cfg = _write_yaml(
        tmp_path / "csv.yaml",
        _csv_config_payload(output_path="csv_out/", reference_period=[1981, 2010]),
    )
    nc_cfg = _write_yaml(
        tmp_path / "nc.yaml",
        {
            "input": {
                "format": "netcdf",
                "path": "precip.nc",
                "variables": {
                    "pr": {"name": "precip"},
                    "hurs": {"name": "rh", "path": "humidity.nc"},
                },
            },
            "year_start_month": 1,
            "reference_period": [1981, 2010],
            "indices": [{"id": "rx5day"}, {"id": "spi", "scales": [1, 3]}],
            "output": {"path": "nc_out/"},
        },
    )

    csv_manifest = run(csv_cfg)
    nc_manifest = run(nc_cfg)
    assert csv_manifest == tmp_path.resolve() / "csv_out" / "manifest.json"
    assert nc_manifest == tmp_path.resolve() / "nc_out" / "manifest.json"
    assert json.loads(nc_manifest.read_text(encoding="utf-8"))["input_paths"] == {
        "pr": str(tmp_path.resolve() / "precip.nc"),
        "hurs": str(tmp_path.resolve() / "humidity.nc"),
    }

    csv_rx5_path = tmp_path / "csv_out" / "rx5day.csv"
    csv_spi_path = tmp_path / "csv_out" / "spi.csv"
    rx5_df = pd.read_csv(csv_rx5_path, dtype={"station": str})
    spi_df = pd.read_csv(csv_spi_path, dtype={"station": str})

    assert list(rx5_df.columns) == ["time", "station", "rx5day", "rx5day_missing_days"]
    assert list(spi_df.columns) == [
        "time",
        "station",
        "spi_1",
        "spi_1_valid_fraction",
        "spi_3",
        "spi_3_valid_fraction",
    ]
    assert set(rx5_df["station"]) == {"007", "ST02"}
    assert rx5_df["time"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
    assert spi_df["time"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
    assert "nan" not in csv_spi_path.read_text(encoding="utf-8").lower()
    spi_raw_df = pd.read_csv(csv_spi_path, dtype=str, keep_default_na=False)
    first_two_months = spi_raw_df["time"].isin(["1981-01-01", "1981-02-01"])
    assert spi_raw_df[first_two_months]["spi_3"].tolist() == [""] * (2 * len(STATIONS))

    with (
        xr.open_dataset(tmp_path / "nc_out" / "rx5day.nc", engine="h5netcdf") as nc_rx5,
        xr.open_dataset(tmp_path / "nc_out" / "spi.nc", engine="h5netcdf") as nc_spi,
    ):
        _assert_csv_matches_netcdf(rx5_df, nc_rx5, ("rx5day", "rx5day_missing_days"))
        _assert_csv_matches_netcdf(
            spi_df,
            nc_spi,
            ("spi_1", "spi_1_valid_fraction", "spi_3", "spi_3_valid_fraction"),
        )


def test_manifest_records_versions_and_reference(tmp_path: Path) -> None:
    dates, values = _make_daily_rain("1981-01-01", "2010-12-31")
    _write_csv_dataset(tmp_path, dates, values)
    cfg_path = _write_yaml(
        tmp_path / "config.yaml",
        _csv_config_payload(reference_period=[1981, 2010]),
    )

    manifest_path = run(cfg_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["status"] == "ok"
    assert "input_path" not in manifest
    assert manifest["input_paths"] == {"pr": str((tmp_path / "weather").resolve())}
    assert manifest["output_files"] == ["rx5day.csv", "spi.csv"]
    assert manifest["config"]["reference_period"] == [1981, 2010]

    versions = manifest["versions"]
    assert versions["python"] == platform.python_version()
    for package in ("climate-indicate", "xclim", "climate-indices", "xarray", "numpy", "scipy"):
        assert versions[package] == importlib.metadata.version(package)


def test_existing_results_are_not_overwritten(tmp_path: Path) -> None:
    out_dir = tmp_path / "results"
    out_dir.mkdir()
    sentinel = out_dir / "keep.txt"
    sentinel.write_text("existing", encoding="utf-8")

    cfg_path = _write_yaml(
        tmp_path / "config.yaml",
        _csv_config_payload(
            output_path="results/",
            indices=[{"id": "rx5day"}],
        ),
    )

    with pytest.raises(FileExistsError):
        run(cfg_path)
    assert sentinel.read_text(encoding="utf-8") == "existing"


def test_existing_empty_output_folder_is_used(tmp_path: Path) -> None:
    dates, values = _make_daily_rain("2001-01-01", "2002-12-31")
    _write_csv_dataset(tmp_path, dates, values)
    out_dir = tmp_path / "results"
    out_dir.mkdir()

    cfg_path = _write_yaml(
        tmp_path / "config.yaml",
        _csv_config_payload(output_path="results/", indices=[{"id": "rx5day"}]),
    )

    manifest_path = run(cfg_path)
    assert manifest_path == out_dir.resolve() / "manifest.json"
    assert manifest_path.is_file()
    assert (out_dir / "rx5day.csv").is_file()


def test_reference_period_checked_for_rx5day_only(tmp_path: Path) -> None:
    dates, values = _make_daily_rain("2001-01-01", "2002-12-31")
    _write_csv_dataset(tmp_path, dates, values)
    out_dir = tmp_path / "results"

    cfg_path = _write_yaml(
        tmp_path / "config.yaml",
        _csv_config_payload(
            output_path="results/",
            reference_period=[1950, 1979],
            indices=[{"id": "rx5day"}],
        ),
    )

    with pytest.raises(ValueError, match="1950"):
        run(cfg_path)
    assert not out_dir.exists()
    assert list(tmp_path.glob(".results*")) == []


def test_failed_run_leaves_no_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dates, values = _make_daily_rain("1981-01-01", "2010-12-31")
    _write_csv_dataset(tmp_path, dates, values)
    out_dir = tmp_path / "results"

    def _fail_spi(*_args: Any, **_kwargs: Any) -> xr.Dataset:
        raise ValueError("simulated spi failure")

    monkeypatch.setitem(runner._INDICES, "spi", _fail_spi)

    cfg_path = _write_yaml(
        tmp_path / "config.yaml",
        _csv_config_payload(
            output_path="results/",
            reference_period=[1981, 2010],
            indices=[{"id": "rx5day"}, {"id": "spi", "scales": [1]}],
        ),
    )

    with pytest.raises(ValueError, match="simulated spi failure"):
        run(cfg_path)
    assert not out_dir.exists()
    assert list(tmp_path.glob(".results*")) == []


@pytest.mark.parametrize("command", ["validate", "run"])
def test_cli_has_empty_stderr(tmp_path: Path, command: str) -> None:
    _write_csv_dataset(tmp_path, *_make_daily_rain("2001-01-01", "2001-12-31"))
    config = _write_yaml(
        tmp_path / "config.yaml", _csv_config_payload(indices=[{"id": "rx5day"}])
    )
    result = subprocess.run(
        [sys.executable, "-m", "climate_indicate.cli", command, str(config)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stderr == ""


def test_validate_bad_config_returns_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = _csv_config_payload(indices=[{"id": "rx5day"}])
    payload["indicies"] = payload["indices"]
    cfg_path = _write_yaml(tmp_path / "bad.yaml", payload)

    exit_code = main(["validate", str(cfg_path)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert "indicies" in captured.err
    assert "Traceback" not in captured.err


def test_validate_duplicate_indices_reports_indices(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = _write_yaml(
        tmp_path / "duplicate.yaml",
        _csv_config_payload(indices=[{"id": "rx5day"}, {"id": "rx5day"}]),
    )

    exit_code = main(["validate", str(cfg_path)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.startswith("config")
    assert "indices" in captured.err
    assert "Traceback" not in captured.err


def test_run_returns_0_and_prints_manifest_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dates, values = _make_daily_rain("1981-01-01", "2010-12-31")
    _write_csv_dataset(tmp_path, dates, values)
    cfg_path = _write_yaml(
        tmp_path / "config.yaml",
        _csv_config_payload(reference_period=[1981, 2010]),
    )

    exit_code = main(["run", str(cfg_path)])
    captured = capsys.readouterr()

    expected_manifest = tmp_path.resolve() / "results" / "manifest.json"
    assert exit_code == 0
    assert Path(captured.out.strip()) == expected_manifest
    assert expected_manifest.is_file()
    assert captured.err == ""


@pytest.mark.parametrize("reference", [None, [1981, 2010]])
def test_temperature_only_run(tmp_path: Path, reference: list[int] | None) -> None:
    _write_csv_dataset(tmp_path, pd.date_range("2001-01-01", periods=2), np.ones((2, 2)))
    payload = _csv_config_payload(indices=[{"id": "txx"}], reference_period=reference)
    payload["input"]["variables"] = {"tasmax": {"name": "precip", "units": "degC"}}
    cfg = _write_yaml(tmp_path / "config.yaml", payload)
    if reference is None:
        table = pd.read_csv(run(cfg).parent / "txx.csv")
        assert table["txx"].isna().all()
        assert table["txx_missing_days"].tolist() == [363, 363]
    else:
        with pytest.raises(ValueError, match="1981"):
            run(cfg)
        assert not (tmp_path / "results").exists()


def test_results_folder_has_the_rights_of_a_new_folder(tmp_path: Path) -> None:
    _write_csv_dataset(tmp_path, *_make_daily_rain("2001-01-01", "2001-12-31"))
    config = _write_yaml(
        tmp_path / "config.yaml", _csv_config_payload(indices=[{"id": "rx5day"}])
    )
    folder = run(config).parent
    plain = tmp_path / "plain"
    plain.mkdir()
    if sys.platform != "win32":
        assert folder.stat().st_mode == plain.stat().st_mode
        return
    rights = [
        subprocess.run(["icacls", path.name], cwd=tmp_path, capture_output=True, text=True, check=True)
        .stdout.replace(path.name, "")
        .split()
        for path in (folder, plain)
    ]
    assert rights[0] == rights[1]
