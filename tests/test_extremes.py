"""Tests of the extreme indices against slow, independent day-by-day counts."""

from collections.abc import Callable
from functools import partial
from itertools import groupby

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from dask.callbacks import Callback
from xclim.indicators import atmos

from climate_indicate.indices import drought, precipitation, streamflow, temperature
from climate_indicate.quality import standardize_temperature

REFERENCE = (1981, 2010)
Index = Callable[[xr.DataArray], xr.Dataset]
RAIN: dict[str, Index] = {
    "rx1day": partial(precipitation.calculate_rx_nday, days=1),
    "rx3day": partial(precipitation.calculate_rx_nday, days=3),
    "prcptot": precipitation.calculate_prcptot,
    "sdii": precipitation.calculate_sdii,
    "cdd": precipitation.calculate_cdd,
    "cwd": precipitation.calculate_cwd,
    "r95p": lambda pr: precipitation.calculate_heavy_rain(pr, REFERENCE, percentile=95),
    "r99p": lambda pr: precipitation.calculate_heavy_rain(pr, REFERENCE, percentile=99),
    "r20mm": lambda pr: precipitation.calculate_rain_days(pr, [20]),
}
TEMPERATURE: dict[str, Index] = {
    "txn": partial(temperature.calculate_temperature_extreme, name="txn"),
    "tnx": partial(temperature.calculate_temperature_extreme, name="tnx"),
    "hot_spell": temperature.calculate_hot_spell,
    "cold_days": temperature.calculate_cold_days,
    "tropical_nights": temperature.calculate_tropical_nights,
    "tx10p": lambda t: temperature.calculate_percentile_days(
        t, REFERENCE, name="tx10p"
    ),
    "tn90p": lambda t: temperature.calculate_percentile_days(
        t, REFERENCE, name="tn90p"
    ),
    "wsdi": lambda t: temperature.calculate_wsdi(t, REFERENCE),
    "csdi": lambda t: temperature.calculate_csdi(t, REFERENCE),
}
FLOW: dict[str, Index] = {
    "q_min": partial(streamflow.calculate_q_lowest, days=1),
    "q30min": partial(streamflow.calculate_q_lowest, days=30),
    "q3max": partial(streamflow.calculate_q_highest, days=3),
    "q7max": partial(streamflow.calculate_q_highest, days=7),
    "q5": partial(streamflow.calculate_q_exceeded, percent=5),
    "q10": partial(streamflow.calculate_q_exceeded, percent=10),
    "q90": partial(streamflow.calculate_q_exceeded, percent=90),
    "flashiness": streamflow.calculate_flashiness,
    "high_flow_days": lambda q: streamflow.calculate_high_flow(q, REFERENCE),
    "low_flow_days": lambda q: streamflow.calculate_low_flow(q, REFERENCE),
}


def _create(values: np.ndarray, units: str, start: str = "1981-01-01") -> xr.DataArray:
    time = pd.date_range(start, periods=len(values), freq="D")
    return xr.DataArray(
        np.asarray(values, float), {"time": time}, "time", attrs={"units": units}
    )


def _create_noise(seed: int) -> np.ndarray:
    size = pd.date_range("1981-01-01", "2011-12-31").size
    noise = np.random.default_rng(seed).normal(0, 1, size)
    for day in range(1, size):
        noise[day] += 0.8 * noise[day - 1]
    return noise


def _create_rain() -> xr.DataArray:
    return _create(np.maximum(0, 12 * _create_noise(1)).round(1), "mm d-1")


def _create_temperature() -> xr.DataArray:
    day = np.arange(_create_noise(2).size)
    season = 8 * np.sin(2 * np.pi * (day - 100) / 365.25)
    return _create(24 + season + 3 * _create_noise(2), "degC")


def _create_flow() -> xr.DataArray:
    return _create(100 * np.exp(0.6 * _create_noise(3)), "m3 s-1")


CASES = [
    *((name, f, _create_rain) for name, f in RAIN.items()),
    *((name, f, _create_temperature) for name, f in TEMPERATURE.items()),
    *((name, f, _create_flow) for name, f in FLOW.items()),
]


@pytest.mark.parametrize(("name", "calculate", "create"), CASES)
def test_missing_days_blank_the_year(
    name: str, calculate: Index, create: Callable[[], xr.DataArray]
) -> None:
    da = create()
    da[400:415] = np.nan  # 15 days in 1982
    da[800:816] = np.nan  # 16 days in 1983
    result = calculate(da)
    assert result[name].isnull().values.nonzero()[0].tolist() == [2]
    missing = [str(key) for key in result if str(key).endswith("_missing_days")]
    assert len(missing) == 1
    assert result[missing[0]].values[:4].tolist() == [0, 15, 16, 0]


@pytest.mark.parametrize(("name", "calculate", "create"), CASES)
def test_dask_gives_the_same_result_without_loading(
    name: str, calculate: Index, create: Callable[[], xr.DataArray]
) -> None:
    da = create().expand_dims(cell=2, axis=1).copy()
    da[:, 1] = da[:, 1] * 1.1
    da[500, 1] = np.nan
    computed: list[object] = []
    with Callback(start=computed.append):
        lazy = calculate(da.chunk(time=1000, cell=1))
    assert not computed
    assert lazy[name].chunks is not None
    assert lazy[name].dims == ("time", "cell")
    xr.testing.assert_allclose(lazy.compute(), calculate(da))


@pytest.mark.parametrize(("name", "calculate", "create"), CASES)
def test_calendar_without_leap_days(
    name: str, calculate: Index, create: Callable[[], xr.DataArray]
) -> None:
    da = create()
    result = calculate(da.convert_calendar("noleap"))
    assert result[name].sizes["time"] == 31
    assert result[name].notnull().all()


def test_drought_summary_stays_lazy() -> None:
    rain = _create_rain()
    computed: list[object] = []
    with Callback(start=computed.append):
        lazy = drought.calculate_spi_drought(rain.chunk(time=1000), 3, REFERENCE)
    assert not computed
    expected = drought.calculate_spi_drought(rain, 3, REFERENCE)
    xr.testing.assert_allclose(lazy.compute(), expected)


def _find_runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """Return first position and length of each run of True."""
    runs, day = [], 0
    for value, group in groupby(flags.tolist()):
        length = len(list(group))
        if value:
            runs.append((day, length))
        day += length
    return runs


def _get_longest(flags: np.ndarray, years: np.ndarray) -> list[int]:
    longest = dict.fromkeys(np.unique(years).tolist(), 0)
    for first, length in _find_runs(flags):
        for day in range(first, first + length):
            year = int(years[day])
            longest[year] = max(longest[year], day - first + 1)
    return list(longest.values())


def test_dry_spell_keeps_its_length_across_new_year() -> None:
    values = np.full(730, 5.0)
    values[355:380] = 0  # 10 days in 1981 and 15 in 1982
    assert precipitation.calculate_cdd(
        _create(values, "mm d-1")
    ).cdd.values.tolist() == [10, 25]
    values[370] = np.nan
    assert precipitation.calculate_cdd(
        _create(values, "mm d-1")
    ).cdd.values.tolist() == [10, 15]


def test_spells_match_a_day_by_day_count() -> None:
    rain, warm = _create_rain(), _create_temperature()
    years = rain.time.dt.year.values
    for actual, flags in (
        (precipitation.calculate_cdd(rain).cdd, rain < 1),
        (precipitation.calculate_cwd(rain).cwd, rain >= 1),
        (temperature.calculate_hot_spell(warm, 33).hot_spell, warm >= 33),
        (temperature.calculate_cold_days(warm, 16).cold_spell, warm <= 16),
    ):
        assert actual.values.tolist() == _get_longest(flags.values, years)


def test_rain_amounts_match_pandas() -> None:
    rain = _create_rain()
    table = rain.to_series()
    wet = table[table >= 1]
    years = wet.groupby(pd.DatetimeIndex(wet.index).year)
    np.testing.assert_allclose(
        precipitation.calculate_prcptot(rain).prcptot, years.sum()
    )
    np.testing.assert_allclose(precipitation.calculate_sdii(rain).sdii, years.mean())
    result = precipitation.calculate_rain_days(rain, [10, 10.00001, 12.5])
    assert {"r10mm", "r10.00001mm"} <= set(result)
    for name, limit in (("r10mm", 10), ("r12.5mm", 12.5)):
        np.testing.assert_array_equal(
            result[name], years.agg(lambda v, x=limit: (v >= x).sum())
        )


@pytest.mark.parametrize("value", [1.0, 10.2])
def test_rain_equal_to_the_threshold_counts_in_float32(value: float) -> None:
    rain = _create(np.full(365, value), "mm d-1").astype("float32", keep_attrs=True)
    result = precipitation.calculate_rain_days(rain, [value])
    assert result[f"r{value:g}mm"].item() == 365
    flux = (rain / 86_400).astype("float32") * np.float32(86_400)
    flux.attrs["units"] = "mm d-1"
    assert precipitation.calculate_cwd(flux).cwd.item() == 365


@pytest.mark.parametrize("days", [0, -3])
def test_window_of_no_days_is_rejected(days: int) -> None:
    with pytest.raises(ValueError, match="window"):
        precipitation.calculate_rx_nday(_create_rain(), days=days)
    with pytest.raises(ValueError, match="window"):
        streamflow.calculate_q_highest(_create_flow(), days=days)


def test_heavy_rain_by_hand() -> None:
    rain = _create_rain()
    result = precipitation.calculate_heavy_rain(rain, REFERENCE, percentile=95)
    reference = rain.sel(time=slice("1981", "2010")).values
    wet = np.sort(reference[reference >= 1])
    position = 0.95 * (wet.size + 1 / 3) + 1 / 3 - 1  # Hyndman and Fan, type 8
    low = int(position)
    limit = wet[low] + (position - low) * (wet[low + 1] - wet[low])
    np.testing.assert_allclose(result.r95p_threshold, limit)
    year = rain.sel(time="1990").values
    heavy = year[year > limit]
    row = result.sel(time="1990").squeeze()
    assert row.r95p == pytest.approx(heavy.sum())
    assert row.r95p_days == heavy.size
    assert row.r95p_percent == pytest.approx(100 * heavy.sum() / year[year >= 1].sum())


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("limit", [15.1, 20.1, 35.0, 35.3])
def test_kelvin_equal_to_a_limit_counts_like_celsius(dtype: str, limit: float) -> None:
    kelvin = _create(np.full(365, limit + 273.15), "K").astype(dtype)
    converted = standardize_temperature(kelvin, "tas").rename(None)
    assert converted.dtype == dtype
    for da in (converted, _create(np.full(365, limit), "degC")):
        assert temperature.calculate_hot_days(da, limit).hot_days.item() == 365
        assert temperature.calculate_hot_spell(da, limit).hot_spell.item() == 365
        cold = temperature.calculate_cold_days(da, limit)
        assert cold.cold_days.item() == cold.cold_spell.item() == 365
        nights = temperature.calculate_tropical_nights(da, limit)
        assert nights.tropical_nights.item() == 0


def test_warm_spell_days_match_a_count() -> None:
    warm = _create_temperature()
    exceeds, _ = temperature._find_exceeding_days(warm, REFERENCE, 90, above=True)
    expected = np.zeros(31)
    years = warm.time.dt.year.values - 1981
    for first, length in _find_runs(exceeds.values):
        if length >= 6:
            np.add.at(expected, years[first : first + length], 1)
    assert expected.sum() > 50
    result = temperature.calculate_wsdi(warm, REFERENCE).wsdi
    np.testing.assert_array_equal(result, expected)
    # Mirrored temperatures turn warm spells into cold spells.
    mirrored = (30 - warm).assign_attrs(units="degC")
    np.testing.assert_array_equal(
        temperature.calculate_csdi(mirrored, REFERENCE).csdi, expected
    )


def test_dry_spell_matches_xclim_when_none_crosses_new_year() -> None:
    rain = _create_rain()
    rain[rain.time.dt.dayofyear == 1] = 5
    rain[(rain.time.dt.month == 12) & (rain.time.dt.day == 31)] = 5
    expected = atmos.maximum_consecutive_dry_days(rain, thresh="1 mm/day", freq="YS")
    np.testing.assert_array_equal(precipitation.calculate_cdd(rain).cdd, expected.cdd)


def test_flood_events_by_hand() -> None:
    q = np.full(365 * 30 + 8, 10.0)
    for first, length in ((100, 3), (106, 2), (113, 4), (363, 5)):
        q[first : first + length] = 110
    result = streamflow.calculate_high_flow(_create(q, "m3 s-1"), (1981, 2010))
    assert result.high_flow_threshold.values[0] == 10
    # A 3-day gap joins two peaks, a 5-day gap parts them; one flood crosses New Year.
    assert result.high_flow_events.values[:3].tolist() == [3, 0, 0]
    assert result.high_flow_days.values[:3].tolist() == [11, 3, 0]
    assert result.high_flow_spell.values[:3].tolist() == [4, 5, 0]
    np.testing.assert_allclose(result.high_flow_volume[:2], [95.04, 25.92])


def test_low_flow_mirrors_high_flow() -> None:
    q = _create_flow()
    low = streamflow.calculate_low_flow(q, REFERENCE, 90)
    reference = np.sort(q.sel(time=slice("1981", "2010")).values)
    position = 0.1 * (reference.size + 1) - 1
    limit = np.interp(position, np.arange(reference.size), reference)
    np.testing.assert_allclose(low.low_flow_threshold, limit)
    year = q.sel(time="2003").values
    row = low.sel(time="2003").squeeze()
    assert row.low_flow_days == (year < limit).sum() > 0
    deficit = np.maximum(limit - year, 0).sum() * 0.0864
    assert row.low_flow_volume == pytest.approx(deficit)


@pytest.mark.parametrize("value", [0.1, 11.7, 4000.3])
def test_constant_flow_has_no_events(value: float) -> None:
    q = _create(np.full(365 * 31, value), "m3 s-1").astype("float32")
    q.attrs["units"] = "m3 s-1"
    assert streamflow.calculate_high_flow(q, REFERENCE).high_flow_days.sum() == 0
    assert streamflow.calculate_low_flow(q, REFERENCE).low_flow_days.sum() == 0


def test_river_dry_on_more_days_than_the_threshold_has_no_low_flow() -> None:
    q = np.ones(10_957)
    q[:547] = 0
    q[-18:] = np.nan
    result = streamflow.calculate_low_flow(_create(q, "m3 s-1"), REFERENCE)
    assert (result.low_flow_threshold == 0).all()
    assert result.low_flow_days.sum() == 0


def test_threshold_needs_most_of_the_reference() -> None:
    q, rain = _create_flow(), _create_rain()
    q[: 365 * 7] = np.nan
    rain[: 365 * 7] = np.nan
    high = streamflow.calculate_high_flow(q, REFERENCE)
    heavy = precipitation.calculate_heavy_rain(rain, REFERENCE, percentile=95)
    for result in (
        high.high_flow_days,
        high.high_flow_volume,
        heavy.r95p,
        heavy.r95p_days,
    ):
        assert result.isnull().all()


def test_flashiness_by_hand() -> None:
    q = np.full(365, 10.0)
    q[100] = 30  # up 20, down 20
    q[200] = np.nan
    result = streamflow.calculate_flashiness(_create(q, "m3 s-1")).flashiness
    # Days 0, 200 and 201 have no change; the rest add to 361 * 10 + 30.
    assert result.item() == pytest.approx(40 / 3640)


def test_yearly_flow_windows_by_hand() -> None:
    q = _create(np.arange(1, 366), "m3 s-1")
    assert streamflow.calculate_q_lowest(q, days=1).q_min.item() == 1
    assert streamflow.calculate_q_lowest(q, days=30).q30min.item() == 15.5
    assert streamflow.calculate_q_highest(q, days=3).q3max.item() == 364
    assert streamflow.calculate_q_highest(q, days=7).q7max.item() == 362
    # Weibull positions of 366: exceeded on 5, 10 and 90% of days.
    assert streamflow.calculate_q_exceeded(q, percent=5).q5.item() == pytest.approx(
        347.7
    )
    assert streamflow.calculate_q_exceeded(q, percent=10).q10.item() == pytest.approx(
        329.4
    )
    assert streamflow.calculate_q_exceeded(q, percent=90).q90.item() == pytest.approx(
        36.6
    )


def test_temperature_counts_by_hand() -> None:
    t = _create(np.repeat([15.0, 20.0, 20.5, 35.0], [5, 100, 200, 60]), "degC")
    cold = temperature.calculate_cold_days(t)
    assert (cold.cold_days.item(), cold.cold_spell.item()) == (5, 5)
    assert temperature.calculate_tropical_nights(t).tropical_nights.item() == 260
    assert temperature.calculate_hot_spell(t).hot_spell.item() == 60
    assert temperature.calculate_temperature_extreme(t, name="txn").txn.item() == 15
    assert temperature.calculate_temperature_extreme(t, name="tnx").tnx.item() == 35


def test_drought_summary_by_hand() -> None:
    time = pd.date_range("2001-01-01", periods=30, freq="MS")
    values = np.zeros(30)
    values[10:15] = [-1, -1.5, -2, -1.2, -0.9]  # November 2001 to March 2002
    index = xr.DataArray(values, {"time": time}, "time", name="spi_3")
    result = drought._summarize_drought(index, 1)
    expected = {
        "months": [2, 2],
        "severe_months": [1, 1],
        "extreme_months": [0, 1],
        "longest": [2, 4],
        "severity": [2.5, 3.2],
        "lowest": [-1.5, -2],
    }
    for key, numbers in expected.items():
        np.testing.assert_allclose(result[f"spi_drought_{key}"], [*numbers, np.nan])
    assert result.spi_drought_missing_months.values.tolist() == [0, 0, 6]


def test_drought_summary_uses_the_index() -> None:
    rain, flow = _create_rain(), _create_flow()
    result = drought.calculate_spi_drought(rain, 3, REFERENCE, 5)
    spi = drought.calculate_spi(rain, [3], REFERENCE).spi_3
    year = spi.sel(time=slice("1997-05", "1998-04"))
    row = result.sel(time="1997-05-01")
    assert row.spi_drought_months == (year <= -1).sum()
    assert row.spi_drought_lowest == year.min()
    result = drought.calculate_sri_drought(flow, 1, REFERENCE)
    sri = drought.calculate_sri(flow, [1], REFERENCE).sri_1
    assert result.sri_drought_months.sum() == (sri <= -1).sum() > 0


def test_year_without_drought_has_plain_zero_severity() -> None:
    time = xr.date_range("2001-01-01", periods=12, freq="MS")
    spi = xr.DataArray(np.ones(12), {"time": time}, "time", name="spi_1")
    severity = drought._summarize_drought(spi, 1).spi_drought_severity
    assert severity == 0
    assert not np.signbit(severity).any()
