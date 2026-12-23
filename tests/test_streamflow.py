"""Tests for streamflow indices."""

from collections.abc import Callable
from functools import partial
from itertools import product
from math import prod

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from dask.callbacks import Callback

from climate_indicate.indices.drought import calculate_spi, calculate_sri
from climate_indicate.indices.streamflow import (
    MAX_MISSING_DAYS_PER_YEAR,
    calculate_bfi,
    calculate_flow_duration,
    calculate_q_exceeded,
    calculate_q_highest,
    calculate_q_lowest,
    calculate_q_mean,
    gather_time,
    separate_base_flow,
)

calculate_q_max = partial(calculate_q_highest, days=1)
calculate_q7min = partial(calculate_q_lowest, days=7)
calculate_q95 = partial(calculate_q_exceeded, percent=95)

Yearly = Callable[[xr.DataArray], xr.Dataset]
YEARLY: list[Yearly] = [
    calculate_q_mean,
    calculate_q_max,
    calculate_q7min,
    calculate_q95,
    calculate_bfi,
]


def _flow_duration(q: xr.DataArray) -> xr.Dataset:
    return calculate_flow_duration(q, [5, 50, 95])


def _sri(q: xr.DataArray) -> xr.Dataset:
    return calculate_sri(q, [1, 3], (1981, 2010))


ALL = [*YEARLY, _flow_duration, _sri]


def _series(values: np.ndarray, start: str = "2001-01-01") -> xr.DataArray:
    time = xr.date_range(start, periods=len(values), freq="D")
    return xr.DataArray(
        np.asarray(values, float),
        coords={"time": time},
        dims="time",
        attrs={"units": "m3 s-1"},
    )


def _random_flow(start: str = "1981-01-01", end: str = "2011-12-31") -> xr.DataArray:
    size = xr.date_range(start, end, freq="D").size
    log_flow = np.random.default_rng(5).normal(0, 0.3, size)
    for day in range(1, size):
        log_flow[day] += 0.9 * log_flow[day - 1]
    return _series(100 * np.exp(log_flow), start)


def test_yearly_flows_by_hand() -> None:
    q = _series(np.arange(1, 366))
    assert calculate_q_mean(q).q_mean.item() == 183
    assert calculate_q_max(q).q_max.item() == 365
    assert calculate_q7min(q).q7min.item() == 4  # mean of 1 to 7
    # Weibull: position 0.05 * (365 + 1) = 18.3 in rising order.
    assert calculate_q95(q).q95.item() == pytest.approx(18.3)


def test_seven_day_window_belongs_to_its_last_day() -> None:
    values = np.full(730, 10.0)
    values[362:369] = 1  # 29 December 2001 to 4 January 2002
    q7min = calculate_q7min(_series(values)).q7min
    # At the end of 2001 a window holds 3 low days.
    np.testing.assert_allclose(q7min, [(3 * 1 + 4 * 10) / 7, 1])


def test_seven_day_window_needs_every_day() -> None:
    values = np.full(365, 10.0)
    values[100:106] = 1
    values[106] = np.nan
    expected = (6 * 1 + 10) / 7
    assert calculate_q7min(_series(values)).q7min.item() == pytest.approx(expected)


@pytest.mark.parametrize("calculate", YEARLY[:4])
def test_too_many_missing_days_give_nan(calculate: Yearly) -> None:
    q = _random_flow("2001-01-01", "2002-12-31")
    q[20 : 20 + MAX_MISSING_DAYS_PER_YEAR] = np.nan
    q[400 : 401 + MAX_MISSING_DAYS_PER_YEAR] = np.nan
    result = calculate(q)
    name = next(iter(result.data_vars))
    assert result[name].isnull().values.tolist() == [False, True]
    assert result[f"{name}_missing_days"].values.tolist() == [15, 16]


def test_hydrological_year() -> None:
    q = _series(np.arange(1, 366), "2001-09-01")
    result = calculate_q_max(q, 9)
    assert str(result.time.values[0])[:10] == "2001-09-01"
    assert result.q_max.item() == 365


def test_flow_duration_by_hand() -> None:
    result = calculate_flow_duration(_series(np.arange(1, 100)), [1, 25, 50, 95, 99])
    # 99 days: a flow of rank m from the top is exceeded m% of the time.
    np.testing.assert_allclose(result.flow_duration, [99, 75, 50, 5, 1])
    assert result.exceedance.attrs["units"] == "%"
    assert (result.flow_duration_valid_fraction == 1).all()


@pytest.mark.parametrize(("missing", "is_missing"), [(20, False), (21, True)])
def test_flow_duration_needs_valid_days(missing: int, is_missing: bool) -> None:
    values = np.arange(100.0)
    values[1 : 1 + missing] = np.nan
    result = calculate_flow_duration(_series(values), [50])
    assert result.flow_duration.isnull().item() is is_missing


def test_flow_duration_uses_the_stations_own_record() -> None:
    q = _random_flow("2001-01-01", "2002-12-31")
    padded = q.pad(time=(1000, 500))
    padded = _series(padded.values, "1998-04-07")
    result, expected = _flow_duration(padded), _flow_duration(q)
    np.testing.assert_allclose(result.flow_duration, expected.flow_duration)
    assert (result.flow_duration_valid_fraction == 1).all()
    empty = _flow_duration(_series(np.full(100, np.nan)))
    assert empty.flow_duration.isnull().all()
    assert (empty.flow_duration_valid_fraction == 0).all()


def test_base_flow_by_hand() -> None:
    # Block minima 10, 8, 20, 9, 12; turning points: 8 (day 7) and 9 (day 17).
    q = np.full(25, 50.0)
    q[[2, 7, 12, 17, 22]] = [10, 8, 20, 9, 12]
    base = separate_base_flow(q)
    assert np.isnan(base[:7]).all()
    assert np.isnan(base[18:]).all()
    np.testing.assert_allclose(base[7:18], 8 + np.arange(11) / 10)


def test_base_flow_never_exceeds_flow() -> None:
    q = _random_flow().values
    base = separate_base_flow(q)
    known = np.isfinite(base)
    assert known.mean() > 0.99
    assert (base[known] <= q[known]).all()


def _separate_slowly(q: np.ndarray) -> np.ndarray:
    """Follow the published steps one block at a time."""
    points = []
    minima = [q[i : i + 5].min() for i in range(0, len(q) - 4, 5)]
    for i in range(1, len(minima) - 1):
        if 0.9 * minima[i] <= min(minima[i - 1], minima[i + 1]):
            points.append((5 * i + int(q[5 * i : 5 * i + 5].argmin()), minima[i]))
    base = np.full(len(q), np.nan)
    for (first, low), (last, high) in zip(points[:-1], points[1:], strict=True):
        for day in range(first, last + 1):
            line = low + (high - low) * (day - first) / (last - first)
            base[day] = min(line, q[day])
    return base


def test_base_flow_matches_step_by_step_method() -> None:
    q = _random_flow("2001-01-01", "2004-12-31").values
    np.testing.assert_allclose(separate_base_flow(q), _separate_slowly(q))


def test_base_flow_is_not_drawn_across_a_gap() -> None:
    q = np.full(60, 10.0)
    q[32] = np.nan  # block 30-34; the blocks beside it are not turning points
    base = separate_base_flow(q)
    np.testing.assert_array_equal(np.flatnonzero(np.isfinite(base))[[0, -1]], [5, 50])
    assert np.isnan(base[21:40]).all()
    assert np.isfinite(base[[20, 40]]).all()


@pytest.mark.parametrize("flow", [0.0, 7.0])
def test_bfi_of_constant_flow(flow: float) -> None:
    result = calculate_bfi(_series(np.full(1095, flow)))
    if flow:
        np.testing.assert_allclose(result.bfi, 1)
    else:
        assert result.bfi.isnull().all()


def test_base_flow_follows_a_dry_river() -> None:
    q = np.zeros(60)
    q[30:40] = 20  # a flood between two dry spells is not base flow
    np.testing.assert_array_equal(separate_base_flow(q)[5:51], 0)


def test_base_flow_ignores_days_before_the_record() -> None:
    q = _random_flow("2001-01-01", "2002-12-31").values
    late = np.concatenate([[np.nan] * 3, q])
    np.testing.assert_array_equal(separate_base_flow(late)[3:], separate_base_flow(q))


@pytest.mark.parametrize(("missing", "is_missing"), [(15, False), (16, True)])
def test_bfi_follows_the_missing_day_limit(missing: int, is_missing: bool) -> None:
    values = np.full(730, 10.0)
    values[:missing] = np.nan
    result = calculate_bfi(_series(values))
    assert result.bfi_undefined_days[0] < 36
    assert result.bfi[0].isnull().item() is is_missing


def test_bfi_accepts_exactly_ten_percent_undefined() -> None:
    time = xr.date_range("2001-01-01", periods=360, calendar="360_day", use_cftime=True)
    q = xr.DataArray(np.full(360, 10.0), coords={"time": time}, dims="time")
    q = q.assign_attrs(units="m3 s-1")
    q[5:8] = 11
    q[100] = np.nan
    result = calculate_bfi(q)
    assert result.bfi_undefined_days.item() == 36
    assert result.bfi.notnull().item()
    q[349:355] = 11  # the last turning point moves away from the end
    q[350:] = 11
    q[354] = np.nan
    result = calculate_bfi(q)
    assert result.bfi_undefined_days.item() > 36
    assert result.bfi_missing_days.item() == 2
    assert result.bfi.isnull().item()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_scaling_the_flow_does_not_change_bfi(dtype: str) -> None:
    q = _series(np.tile(np.repeat([11.7, 13.0], 5), 73)).astype(dtype)
    first, second = calculate_bfi(q), calculate_bfi((10 * q).assign_attrs(q.attrs))
    np.testing.assert_allclose(first.bfi, second.bfi, rtol=1e-6)
    np.testing.assert_array_equal(first.bfi_undefined_days, second.bfi_undefined_days)


def test_small_float32_changes_survive_monthly_sums() -> None:
    q = _random_flow()
    q[:] = 100 + 0.002 * (q.time.dt.year - 1981)
    expected = _sri(q).sri_1
    single = q.astype("float32")
    np.testing.assert_allclose(_sri(single).sri_1, expected, atol=0.01)
    np.testing.assert_allclose(_sri(single.chunk(time=16)).sri_1, expected, atol=0.01)


@pytest.mark.parametrize("calculate", YEARLY)
@pytest.mark.parametrize("month", [0, 13])
def test_wrong_start_month_raises(
    calculate: Callable[[xr.DataArray, int], xr.Dataset], month: int
) -> None:
    with pytest.raises(ValueError, match="year_start_month"):
        calculate(_series(np.ones(365)), month)


def _reject_compute(_graph: object) -> None:
    pytest.fail("The grid must stay lazy")


@pytest.mark.parametrize("calculate", [calculate_q95, calculate_bfi, _flow_duration])
def test_large_grid_stays_lazy_with_bounded_chunks(
    calculate: Yearly, monkeypatch: pytest.MonkeyPatch
) -> None:
    time = xr.date_range("1981-01-01", "1990-12-31", freq="D")
    grid = xr.DataArray(
        da.ones((time.size, 1000, 1000), chunks=(200, 1000, 1000)),
        coords={"time": time},
        dims=("time", "lat", "lon"),
        attrs={"units": "m3 s-1"},
    )
    gathered = []

    def record(q: xr.DataArray) -> xr.DataArray:
        gathered.append(gather_time(q))
        return gathered[-1]

    monkeypatch.setattr("climate_indicate.indices.streamflow.gather_time", record)
    with Callback(start=_reject_compute):
        result = calculate(grid)
    assert all(data.chunks is not None for data in result.data_vars.values())
    chunks = gathered[0].chunks
    assert chunks is not None
    assert chunks[0] == (time.size,)
    assert max(prod(block) for block in product(*chunks)) * 8 <= 256 * 1024**2


def test_bfi_is_ratio_of_volumes() -> None:
    q = _random_flow("2001-01-01", "2003-12-31")
    base = separate_base_flow(q.values)
    chosen = (q.time.dt.year == 2002).values
    expected = base[chosen].sum() / q.values[chosen].sum()
    assert calculate_bfi(q).bfi[1].item() == pytest.approx(expected)


def test_sri_uses_the_spi_method() -> None:
    q = _random_flow()
    sri, spi = _sri(q), calculate_spi(q.assign_attrs(units="mm d-1"), [3], (1981, 2010))
    np.testing.assert_array_equal(sri.sri_3, spi.spi_3)
    assert set(sri) == {
        "sri_1",
        "sri_1_valid_fraction",
        "sri_3",
        "sri_3_valid_fraction",
    }


@pytest.mark.parametrize("calculate", ALL)
def test_chunks_do_not_change_results(calculate: Yearly) -> None:
    q = _random_flow()
    q = xr.concat([q, 2 * q], "station").transpose("time", "station")
    chunked = calculate(q.chunk(time=1000, station=1))
    assert all(da.chunks is not None for da in chunked.data_vars.values())
    xr.testing.assert_allclose(chunked.compute(), calculate(q))


@pytest.mark.parametrize("calculate", ALL)
@pytest.mark.parametrize("use_dask", [False, True])
@pytest.mark.parametrize("bad", [-99, np.inf, 6_660_609])
def test_bad_values_raise(calculate: Yearly, use_dask: bool, bad: float) -> None:
    q = _random_flow()
    q[10] = bad
    if use_dask:
        q = q.chunk(time=1000)
    with pytest.raises(ValueError, match="discharge"):
        calculate(q).compute()


@pytest.mark.parametrize("calculate", ALL)
def test_wrong_units_raise(calculate: Yearly) -> None:
    with pytest.raises(ValueError, match="m3 s-1"):
        calculate(_random_flow().assign_attrs(units="mm d-1"))


@pytest.mark.parametrize("chunks", [None, 100])
@pytest.mark.parametrize("dry_flow", [0.0, 1e-13])
@pytest.mark.parametrize("days", [3, 7, 30])
def test_flood_leaves_no_trace_in_low_flow(
    days: int, dry_flow: float, chunks: int | None
) -> None:
    q = _series(np.full(730, dry_flow))
    q[250:330] = np.random.default_rng(0).gamma(0.5, 900.123, 80)
    if chunks:
        q = q.chunk(time=chunks)
    lowest = calculate_q_lowest(q, days=days)[f"q{days}min"]
    np.testing.assert_allclose(lowest, dry_flow, rtol=1e-12, atol=0)
