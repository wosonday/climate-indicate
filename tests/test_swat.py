"""Tests for reading SWAT 2012 reach output."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from climflow.runner import run
from climflow.swat import read_swat_reaches

HEADER = "       RCH      GIS   MON     AREAkm2  FLOW_INcms FLOW_OUTcms     EVAPcms"
SETTINGS = {
    "NBYR": 4,
    "IYR": 1999,
    "IDAF": 1,
    "IDAL": 366,
    "IPRINT": 1,
    "NYSKIP": 1,
    "ICALEN": 0,
}


def _write_settings(folder: Path, **changes: int) -> None:
    lines = [f"{v:16d}    | {k} : text\n" for k, v in {**SETTINGS, **changes}.items()]
    (folder / "file.cio").write_text("Master file\n" + "".join(lines))


def _write_run(folder: Path, start: str = "2000-01-01", end: str = "2002-12-31") -> int:
    """Write reaches 1 and 2; outflow is 10 * reach + day of the year / 100."""
    days = pd.date_range(start, end)
    rows = ["1", "", " SWAT", HEADER]
    for day in days.day_of_year:
        for reach in (1, 2):
            flow = 10 * reach + day / 100
            rows.append(
                f"REACH{reach:5d}{0:9d}{day:6d}{100:12.4E}{flow / 2:12.4E}{flow:12.4E}"
                f"{0:12.4E}"
            )
    (folder / "output.rch").write_text("\n".join(rows) + "\n", newline="\r\n")
    return len(days)


@pytest.fixture
def swat(tmp_path: Path) -> Path:
    _write_settings(tmp_path, IDAL=365)
    _write_run(tmp_path)
    return tmp_path


def test_reads_named_reaches(swat: Path) -> None:
    q = read_swat_reaches(swat, {"outlet": 2, "upper": 1}, "FLOW_OUTcms")
    assert q.station.values.tolist() == ["outlet", "upper"]
    assert q.time.values[[0, -1]].astype("datetime64[D]").astype(str).tolist() == [
        "2000-01-01",
        "2002-12-31",
    ]
    assert q.attrs["units"] == "m3 s-1"
    np.testing.assert_allclose(q.sel(time="2000-12-31"), [23.66, 13.66])
    inflow = read_swat_reaches(swat, {"outlet": 2}, "FLOW_INcms")
    np.testing.assert_allclose(inflow[0], [10.005])


def test_run_starting_inside_a_year(tmp_path: Path) -> None:
    _write_settings(tmp_path, NYSKIP=0, NBYR=2, IDAF=100, IDAL=0)
    _write_run(tmp_path, "1999-04-10", "2000-12-31")
    q = read_swat_reaches(tmp_path, {"a": 1}, "FLOW_OUTcms")
    assert str(q.time.values[0])[:10] == "1999-04-10"
    np.testing.assert_allclose(q[0], [11.0])


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"IPRINT": 0}, "daily output"),
        ({"ICALEN": 1}, "daily output"),
        ({"NYSKIP": 0}, "file.cio gives"),
        ({"NBYR": 5}, "file.cio gives"),
        ({"IYR": 1998}, "do not match the years"),
        ({"IDAL": 366}, "2002 has no day 366"),
        ({"NYSKIP": 4}, "leaves no days"),
    ],
)
def test_settings_must_fit_the_output(
    swat: Path, changes: dict[str, int], message: str
) -> None:
    # IYR 1998 gives the same number of days, but the leap year moves.
    _write_settings(swat, **{"IDAL": 365, **changes})
    with pytest.raises(ValueError, match=message):
        read_swat_reaches(swat, {"a": 1}, "FLOW_OUTcms")


def test_missing_setting_raises(swat: Path) -> None:
    (swat / "file.cio").write_text("Master file\n")
    with pytest.raises(ValueError, match=r"missing ICALEN, .*NYSKIP"):
        read_swat_reaches(swat, {"a": 1}, "FLOW_OUTcms")


@pytest.mark.parametrize("cut", [30, 77, 77 * 2, 77 * 200])
def test_cut_off_file_raises(swat: Path, cut: int) -> None:
    path = swat / "output.rch"
    path.write_bytes(path.read_bytes()[:-cut])
    with pytest.raises(ValueError, match=r"cut off|file\.cio gives"):
        read_swat_reaches(swat, {"a": 1}, "FLOW_OUTcms")


def test_other_layout_raises(swat: Path) -> None:
    path = swat / "output.rch"
    path.write_text(path.read_text().replace("   MON ", " MON   "), newline="\r\n")
    with pytest.raises(ValueError, match="columns are not"):
        read_swat_reaches(swat, {"a": 1}, "FLOW_OUTcms")


def test_repeated_reach_raises(swat: Path) -> None:
    path = swat / "output.rch"
    lines = path.read_bytes().splitlines(keepends=True)
    days = zip(lines[4::2], lines[5::2], strict=True)
    path.write_bytes(b"".join(lines[:4] + [r for a, b in days for r in (a, b, b)]))
    with pytest.raises(ValueError, match="repeated"):
        read_swat_reaches(swat, {"a": 2}, "FLOW_OUTcms")


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (b"REACH    1        0   100", b"REACH    2        0   100", "order"),
        (b"REACH    2        0   100", b"REACH    2        0   101", "do not match"),
    ],
)
def test_one_wrong_row_raises(swat: Path, old: bytes, new: bytes, message: str) -> None:
    path = swat / "output.rch"
    path.write_bytes(path.read_bytes().replace(old, new, 1))
    with pytest.raises(ValueError, match=message):
        read_swat_reaches(swat, {"a": 1}, "FLOW_OUTcms")


def test_unknown_reach_or_column_raises(swat: Path) -> None:
    with pytest.raises(ValueError, match="no reach 3"):
        read_swat_reaches(swat, {"a": 3}, "FLOW_OUTcms")
    with pytest.raises(ValueError, match="SWAT column"):
        read_swat_reaches(swat, {"a": 1}, "SED_OUTtons")


def test_run_writes_the_same_tables_as_csv(swat: Path) -> None:
    (swat / "stations").mkdir()
    days = pd.date_range("2000-01-01", "2002-12-31")
    pd.DataFrame({"date": days, "q": 20 + days.day_of_year / 100}).to_csv(
        swat / "stations" / "outlet.csv", index=False
    )
    (swat / "stations.csv").write_text("id,name,lat,lon\noutlet,Outlet,13,109\n")
    inputs = {
        "swat": {
            "path": ".",
            "reaches": {"outlet": 2},
            "variables": {"q": {"name": "FLOW_OUTcms"}},
        },
        "csv": {
            "path": "stations",
            "metadata": "stations.csv",
            "variables": {"q": {"name": "q", "units": "m3 s-1"}},
        },
    }
    ids = ["q_mean", "q7min", "q95", "bfi", "flow_duration"]
    for name, source in inputs.items():
        config = {
            "input": {"format": name, **source},
            "indices": [{"id": i} for i in ids],
            "output": {"path": f"out_{name}"},
        }
        (swat / f"{name}.yaml").write_text(yaml.safe_dump(config))
        run(swat / f"{name}.yaml")
    for index in ids:
        first, second = (
            pd.read_csv(swat / f"out_{name}" / f"{index}.csv") for name in inputs
        )
        pd.testing.assert_frame_equal(first, second)
