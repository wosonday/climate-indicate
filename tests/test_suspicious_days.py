"""Tests of the swapped-variable check and the list of doubtful temperatures."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from climflow.cli import main
from climflow.quality import check_temperature_order
from climflow.suspicious_days import find_suspicious_days

TIME = pd.date_range("1991-01-01", "2000-12-31")


def _create_dataset() -> xr.Dataset:
    """Create two stations with a yearly cycle and small daily noise."""
    rng = np.random.default_rng(1)
    season = 5 * np.sin(2 * np.pi * TIME.day_of_year.to_numpy() / 365)[:, None]
    noise = rng.uniform(-2, 2, (2, TIME.size, 2))
    return xr.Dataset(
        {
            "tasmax": (("time", "station"), 30 + season + noise[0]),
            "tasmin": (("time", "station"), 20 + season + noise[1]),
        },
        coords={"time": TIME, "station": ["007", "B"]},
    )


def _write_station_run(folder: Path, dataset: xr.Dataset, **names: str) -> Path:
    (folder / "weather").mkdir()
    for station in dataset.station.values:
        frame = dataset.sel(station=station, drop=True).to_dataframe()
        path = folder / "weather" / f"{station}.csv"
        frame.to_csv(path, index_label="date", date_format="%Y-%m-%d")
    (folder / "stations.csv").write_text("id,name,lat,lon\n007,a,16,107\nB,b,17,107\n")
    config = {
        "input": {
            "format": "csv",
            "path": "weather",
            "metadata": "stations.csv",
            "variables": {k: {"name": v, "units": "degC"} for k, v in names.items()},
        },
        "indices": [{"id": "txx"}],
        "output": {"path": "out"},
    }
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_clean_series_has_no_doubtful_day() -> None:
    assert find_suspicious_days(_create_dataset()).empty


def test_each_rule_names_its_day() -> None:
    data = _create_dataset()
    data.tasmax.loc["1995-07-10", "007"] = 8.0
    data.tasmin.loc["1996-03-01":"1996-03-03", "B"] = 42.0
    data.tasmin.loc["1997-05-05", "B"] = data.tasmax.loc["1997-05-05", "B"]
    rows = find_suspicious_days(data)
    assert rows.station.to_list() == ["007", "B", "B", "B", "B"]
    assert rows.time.dt.strftime("%Y-%m-%d").to_list() == [
        "1995-07-10",
        "1996-03-01",
        "1996-03-02",
        "1996-03-03",
        "1997-05-05",
    ]
    reasons = rows.reason.to_list()
    assert reasons[0] == "tasmax <= tasmin; tasmax far from normal; tasmax jump"
    # The days of a run are not jumps, but they are far from normal.
    assert reasons[1:4] == ["tasmax <= tasmin; tasmin far from normal"] * 3
    assert reasons[4].startswith("tasmax <= tasmin")
    assert rows.tasmax[0] == 8
    assert rows.tasmax_normal[0] == pytest.approx(30, abs=2)


def test_step_and_gap_are_not_jumps() -> None:
    data = _create_dataset()[["tasmax"]]
    data.tasmax.loc["1996-06-01":, "B"] += 20
    data.tasmax.loc["1994-06-02", "007"] = np.nan
    data.tasmax.loc["1994-06-03", "007"] += 20
    rows = find_suspicious_days(data)
    assert "1994-06-03" in rows.time.astype(str).to_list()
    assert not rows.reason.str.contains("jump").any()


def test_short_or_empty_series_has_no_normal() -> None:
    data = _create_dataset().sel(time="1991")
    data["tasmin"] = data.tasmin * np.nan
    rows = find_suspicious_days(data)
    assert rows.empty


def test_other_variables_are_not_enough() -> None:
    with pytest.raises(ValueError, match="needs tasmax"):
        find_suspicious_days(_create_dataset()[[]])


def test_check_command_writes_rows_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = _create_dataset().round(3)
    data.tasmax.loc["1995-07-10", "007"] = 8.0
    config = _write_station_run(tmp_path, data, tasmax="tasmax", tasmin="tasmin")
    table = tmp_path / "days.csv"
    assert main(["check", str(config), str(table)]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == str(table)
    assert captured.err == ""
    rows = pd.read_csv(table, dtype=str)
    assert rows.columns[:3].to_list() == ["station", "time", "reason"]
    assert rows[["station", "time", "tasmax"]].to_numpy().tolist() == [
        ["007", "1995-07-10", "8.0"]
    ]
    assert main(["check", str(config), str(table)]) == 1
    assert "exists" in capsys.readouterr().err


def test_swapped_names_stop_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_station_run(
        tmp_path, _create_dataset(), tasmax="tasmin", tasmin="tasmax"
    )
    assert main(["run", str(config)]) == 1
    message = capsys.readouterr().err
    assert "swapped" in message
    assert "007, B" in message
    assert not (tmp_path / "out").exists()


def test_one_swapped_station_or_cell_is_found() -> None:
    data = _create_dataset()
    tasmax, tasmin = data.tasmax.copy(), data.tasmin.copy()
    tasmax[:, 1], tasmin[:, 1] = data.tasmin[:, 1], data.tasmax[:, 1]
    with pytest.raises(ValueError, match="stations B;"):
        check_temperature_order(tasmax, tasmin)
    grid = {"station": "lat"}
    with pytest.raises(ValueError, match="at 1 cells"):
        check_temperature_order(
            tasmax.rename(grid).chunk(time=500), tasmin.rename(grid).chunk(time=500)
        )


def test_few_inverted_days_and_empty_cells_pass() -> None:
    data = _create_dataset()
    data.tasmax[:1800, 0] = 0
    data.tasmax[:, 1] = np.nan
    check_temperature_order(data.tasmax, data.tasmin)
    data.tasmax[:1900, 0] = 0
    with pytest.raises(ValueError, match="stations 007;"):
        check_temperature_order(data.tasmax, data.tasmin)
