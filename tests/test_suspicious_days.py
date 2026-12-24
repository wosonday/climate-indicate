"""Tests of the swapped-variable check and the list of doubtful temperatures."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from climate_indicate.cli import main
from climate_indicate.indices.temperature import calculate_dtr
from climate_indicate.quality import check_temperature_order, standardize_temperature
from climate_indicate.suspicious_days import find_suspicious_days

TIME = pd.date_range("1991-01-01", "2000-12-31")


def _create_dataset() -> xr.Dataset:
    """Create two stations with a yearly cycle and small daily noise."""
    rng = np.random.default_rng(1)
    season = 5 * np.sin(2 * np.pi * TIME.day_of_year.to_numpy() / 365)[:, None]
    noise = rng.uniform(-2, 2, (2, TIME.size, 2))
    units = {"units": "degC"}
    return xr.Dataset(
        {
            "tasmax": (("time", "station"), 30 + season + noise[0], units),
            "tasmin": (("time", "station"), 20 + season + noise[1], units),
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


def test_other_units_days_and_dimensions_are_rejected() -> None:
    data = _create_dataset()
    kelvin = data.assign(tasmin=(data.tasmin + 273.15).assign_attrs(units="K"))
    with pytest.raises(ValueError, match="units 'degC', got 'K'"):
        find_suspicious_days(kelvin)
    with pytest.raises(ValueError, match="continuous daily time axis"):
        find_suspicious_days(data.drop_sel(time="1995-07-10"))
    with pytest.raises(ValueError, match="tasmax: .* time and station, got time"):
        find_suspicious_days(data.isel(station=0))
    grid = data.rename(station="lat").expand_dims(lon=2)
    with pytest.raises(ValueError, match="tasmax: .* got lon, time, lat"):
        find_suspicious_days(grid)
    frame: Any = data.isel(station=0).to_dataframe()
    with pytest.raises(TypeError, match=r"an xarray\.Dataset, got DataFrame$"):
        find_suspicious_days(frame)


@pytest.mark.parametrize("calendar", ["noleap", "360_day"])
def test_other_calendars_are_checked(calendar: str) -> None:
    data = _create_dataset()
    time = xr.date_range("1991-01-01", periods=3600, calendar=calendar, use_cftime=True)
    data = data.isel(time=slice(3600)).assign_coords(time=time)
    data.tasmax[2000, 1] = 5
    rows = find_suspicious_days(data)
    assert rows.time.to_list() == [time[2000]]


@pytest.mark.parametrize(("calendar", "days"), [("noleap", 365), ("360_day", 360)])
def test_normal_of_new_year_uses_the_days_before_it(calendar: str, days: int) -> None:
    time = xr.date_range("2001-01-01", periods=2 * days, calendar=calendar, use_cftime=True)
    tas = xr.DataArray(np.full((2 * days, 1), 20.0), {"time": time}, ("time", "station"))
    tas[days] = 25
    data = xr.Dataset({"tas": tas.assign_attrs(units="degC")}, {"station": ["A"]})
    # Two years hold 30 days around 1 January, the fewest that give a normal.
    assert find_suspicious_days(data).time.to_list() == [time[days]]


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


def _create_constant(start: str, end: str) -> xr.DataArray:
    time = pd.date_range(start, end)
    values = np.full((time.size, 1), 20.0)
    coords = {"time": time, "station": ["A"]}
    return xr.DataArray(values, coords, ("time", "station"), attrs={"units": "degC"})


@pytest.mark.parametrize(("valid", "found"), [(29, 0), (30, 1)])
def test_normal_needs_30_values(valid: int, found: int) -> None:
    # 15 days around 1 July in two years.
    tas = _create_constant("2001-06-24", "2002-07-08")
    tas.loc["2001-07-01"] = 25
    tas.loc["2001-07-09":"2002-06-23"] = np.nan
    if valid == 29:
        tas.loc["2002-07-05"] = np.nan
    assert len(find_suspicious_days(xr.Dataset({"tas": tas}))) == found


def test_dates_match_between_leap_and_common_years() -> None:
    # 25 December to 8 January twice, across the end of a common and of a leap year.
    tas = _create_constant("2003-12-25", "2005-01-08")
    tas.loc["2004-01-01"] = 25
    tas.loc["2004-01-09":"2004-12-24"] = np.nan
    assert len(find_suspicious_days(xr.Dataset({"tas": tas}))) == 1


def test_rounding_at_the_limits() -> None:
    tasmax = _create_constant("2001-01-01", "2001-01-10") + 0.1
    tasmin = tasmax + 2.3e-14
    check_temperature_order(tasmax, tasmin)
    rows = find_suspicious_days(
        xr.Dataset({"tasmax": tasmax + 2.3e-14, "tasmin": tasmax})
    )
    assert (rows.reason == "tasmax <= tasmin").sum() == 10
    tas = tasmax.copy(data=np.full((10, 1), 9.1))
    tas[4] = 19.1  # 19.1 - 9.1 is a little more than 10
    assert find_suspicious_days(xr.Dataset({"tas": tas})).empty


@pytest.mark.parametrize("inverted", [2, 3])
def test_only_pairs_of_values_count(inverted: int) -> None:
    tasmax = _create_constant("2001-01-01", "2001-01-08")
    tasmin = tasmax - 5
    tasmin[1::2] = np.nan
    tasmin[: 2 * inverted : 2] += 10
    if inverted == 2:
        check_temperature_order(tasmax, tasmin)
        return
    with pytest.raises(ValueError, match="stations A;"):
        check_temperature_order(tasmax, tasmin)


def test_exactly_six_spreads_is_not_far() -> None:
    tas = _create_constant("2001-01-01", "2002-12-31") - 6.9
    tas.loc["2001-07-01"] = 16.1  # 16.1 - 13.1 is a little more than 3
    assert find_suspicious_days(xr.Dataset({"tas": tas})).empty
    tas.loc["2001-07-01"] = 16.2
    assert len(find_suspicious_days(xr.Dataset({"tas": tas}))) == 1


def test_equal_kelvin_and_celsius_give_zero_range() -> None:
    series = _create_constant("2001-01-01", "2001-12-31")
    tasmax = series.copy(data=np.full(series.shape, 20.1)).assign_attrs(units="degC")
    kelvin = series.copy(data=np.full(series.shape, 293.25)).assign_attrs(units="K")
    result = calculate_dtr(standardize_temperature(kelvin, "tasmin"), tasmax)
    assert result.dtr.item() == 0
    assert result.dtr_missing_days.item() == 0
