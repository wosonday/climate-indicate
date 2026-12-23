from functools import partial

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climate_indicate.indices.precipitation import calculate_rx_nday

calculate_rx5day = partial(calculate_rx_nday, days=5)


def _sample_pr(*, calendar: str = "standard", use_cftime: bool = False) -> xr.DataArray:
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
    assert out["rx5day_missing_days"].values.tolist() == [0, 0]


def test_missing_row_raises() -> None:
    with pytest.raises(ValueError, match="daily"):
        calculate_rx5day(_sample_pr().drop_sel(time="2001-12-31"))


def test_too_many_missing_days_blank_only_their_year() -> None:
    pr = _sample_pr()
    pr[100:115] = np.nan
    assert calculate_rx5day(pr)["rx5day"].values == pytest.approx([15.0, 50.0])
    pr[115] = np.nan
    out = calculate_rx5day(pr)
    assert np.isnan(out["rx5day"].values[0])
    assert out["rx5day"].values[1] == pytest.approx(50.0)
    assert out["rx5day_missing_days"].values.tolist() == [16, 0]


def test_window_needs_every_day() -> None:
    pr = _sample_pr()
    pr[12] = np.nan  # inside the wettest 5 days, 1 to 5 mm
    out = calculate_rx5day(pr)
    # Full windows start after the gap and hold only the 4 and 5 mm days.
    assert out["rx5day"].values == pytest.approx([9.0, 50.0])


def test_november_year_start() -> None:
    out = calculate_rx5day(_sample_pr(), year_start_month=11)
    values = out["rx5day"].values
    assert len(values) == 3
    assert out["rx5day"].time.dt.strftime("%Y-%m-%d").values.tolist() == [
        "2000-11-01",
        "2001-11-01",
        "2002-11-01",
    ]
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
    pr[98:103] = 20.0
    expected = calculate_rx5day(pr)
    chunked = calculate_rx5day(pr.chunk({"time": 100}))
    assert chunked["rx5day"].chunks is not None
    assert chunked["rx5day_missing_days"].chunks is not None
    xr.testing.assert_allclose(chunked.compute(), expected)


def test_noleap_calendar() -> None:
    pr = _sample_pr(calendar="noleap", use_cftime=True)
    out = calculate_rx5day(pr)
    assert out["rx5day"].values == pytest.approx([15.0, 50.0])
    assert out["rx5day_missing_days"].values.tolist() == [0, 0]
    assert out["rx5day"].time.dt.calendar == "noleap"


@pytest.mark.parametrize("units", [None, "kg m-2 s-1"])
def test_rejects_invalid_units(units: str | None) -> None:
    pr = _sample_pr()
    if units is None:
        pr.attrs.pop("units")
    else:
        pr.attrs["units"] = units
    with pytest.raises(ValueError, match="mm d-1"):
        calculate_rx5day(pr)


def test_six_consecutive_wet_days_uses_five_day_window() -> None:
    time = xr.date_range("2001-01-01", "2001-12-31", freq="D")
    values = np.zeros(len(time), dtype=float)
    values[20:26] = 10.0
    pr = xr.DataArray(
        values,
        dims="time",
        coords={"time": time},
        attrs={"units": "mm d-1"},
        name="pr",
    )
    out = calculate_rx5day(pr)
    assert out["rx5day"].values == pytest.approx([50.0])


@pytest.mark.parametrize(
    ("calendar", "end_date"),
    [("noleap", "2004-12-31"), ("360_day", "2004-12-30")],
)
def test_non_standard_calendars_leap_year_2004(calendar: str, end_date: str) -> None:
    time = xr.date_range(
        "2004-01-01",
        end_date,
        freq="D",
        calendar=calendar,
        use_cftime=True,
    )
    pr = xr.DataArray(
        np.full(len(time), 2.0, dtype=float),
        dims="time",
        coords={"time": time},
        attrs={"units": "mm d-1"},
        name="pr",
    )
    out = calculate_rx5day(pr)
    assert out["rx5day_missing_days"].values.tolist() == [0]
    assert np.isfinite(out["rx5day"].values).all()
    assert out["rx5day"].values == pytest.approx([10.0])
    assert out["rx5day"].time.dt.calendar == calendar


@pytest.mark.parametrize("chunks", [None, 100])
@pytest.mark.parametrize("days", [3, 5])
def test_heavy_rain_leaves_no_trace_in_later_windows(
    days: int, chunks: int | None
) -> None:
    time = xr.date_range("2001-01-01", "2002-12-31", freq="D")
    rain = np.zeros(time.size)
    rain[:300] = np.random.default_rng(0).gamma(0.5, 100.123, 300)
    pr = xr.DataArray(rain, {"time": time}, "time", attrs={"units": "mm d-1"})
    if chunks:
        pr = pr.chunk(time=chunks)
    highest = calculate_rx_nday(pr, days=days)[f"rx{days}day"]
    assert highest[0] > 0
    assert highest[1] == 0
