import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climflow.indices.precipitation import calculate_rx5day


def _sample_pr(
    *, calendar: str = "standard", use_cftime: bool = False
) -> xr.DataArray:
    time = xr.date_range(
        "2001-01-01",
        "2002-12-31",
        freq="D",
        calendar=calendar,
        use_cftime=use_cftime,
    )
    values = np.zeros(len(time), dtype=float)
    values[10:15] = [1.0, 2.0, 3.0, 4.0, 5.0]
    values[400] = 50.0
    return xr.DataArray(
        values,
        dims="time",
        coords={"time": time},
        attrs={"units": "mm d-1"},
        name="pr",
    )


def test_known_values() -> None:
    out = calculate_rx5day(_sample_pr())
    assert out["rx5day"].values == pytest.approx([15.0, 50.0])
    assert out["rx5day"].attrs["units"] == "mm"
    assert out["rx5day_valid_fraction"].values == pytest.approx([1.0, 1.0])


def test_missing_day_blanks_only_its_year() -> None:
    pr = _sample_pr()
    pr[100] = np.nan
    out = calculate_rx5day(pr)
    assert np.isnan(out["rx5day"].values[0])
    assert out["rx5day"].values[1] == pytest.approx(50.0)
    assert out["rx5day_valid_fraction"].values == pytest.approx([364 / 365, 1.0])


def test_november_year_start() -> None:
    out = calculate_rx5day(_sample_pr(), year_start_month=11)
    values = out["rx5day"].values
    assert len(values) == 3
    assert np.isnan(values[0])
    assert values[1] == pytest.approx(50.0)
    assert np.isnan(values[2])


def test_event_across_new_year() -> None:
    time = pd.date_range("2001-01-01", "2002-12-31", freq="D")
    mask = (time >= pd.Timestamp("2001-12-29")) & (time <= pd.Timestamp("2002-01-02"))
    pr = xr.DataArray(
        np.where(mask, 10.0, 0.0),
        dims="time",
        coords={"time": time},
        attrs={"units": "mm d-1"},
        name="pr",
    )
    out = calculate_rx5day(pr)
    assert out["rx5day"].values == pytest.approx([30.0, 50.0])


def test_chunking_does_not_change_result() -> None:
    pr = _sample_pr()
    expected = calculate_rx5day(pr)
    chunked = calculate_rx5day(pr.chunk({"time": 100})).compute()
    xr.testing.assert_allclose(chunked, expected)


def test_noleap_calendar() -> None:
    pr = _sample_pr(calendar="noleap", use_cftime=True)
    out = calculate_rx5day(pr)
    assert out["rx5day"].values == pytest.approx([15.0, 50.0])
    assert out["rx5day_valid_fraction"].values == pytest.approx([1.0, 1.0])
    assert out["rx5day"].time.dt.calendar == "noleap"
