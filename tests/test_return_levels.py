"""Tests for values with a given annual exceedance probability."""

from math import log

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from dask.callbacks import Callback
from scipy.special import gamma
from scipy.stats import genextreme

from climate_indicate.indices.return_levels import (
    calculate_aep,
    calculate_l_moments,
    fit_gev,
)


def _create_years(values: np.ndarray, units: str = "m3 s-1") -> xr.DataArray:
    time = pd.date_range("1981-01-01", periods=len(values), freq="YS")
    return xr.DataArray(
        values, {"time": time}, "time", name="q_max", attrs={"units": units}
    )


def test_l_moments_by_hand() -> None:
    # Mean 3; half the mean difference of all pairs is 1; symmetric.
    assert calculate_l_moments(np.array([5.0, 1, 4, 2, 3])) == pytest.approx((3, 1, 0))


@pytest.mark.parametrize("shape", [-0.2, -0.05, 0, 0.05, 0.2])
def test_fit_returns_the_parameters_of_a_long_sample(shape: float) -> None:
    probability = (np.arange(1, 20_001) - 0.5) / 20_000
    sample = genextreme.ppf(probability, shape, 100, 20)
    location, scale, fitted = fit_gev(sample)
    assert location == pytest.approx(100, abs=0.2)
    assert scale == pytest.approx(20, rel=0.01)
    assert fitted == pytest.approx(shape, abs=0.005)


def test_levels_follow_the_published_formula() -> None:
    values = np.random.default_rng(1).gumbel(500, 150, 41)
    x = np.sort(values)
    pairs = np.abs(np.subtract.outer(x, x)).sum() / (41 * 40)
    n = np.arange(41)
    b2 = (n * (n - 1) * x).sum() / (41 * 40 * 39)
    b1 = (n * x).sum() / (41 * 40)
    skewness = (6 * b2 - 6 * b1 + x.mean()) / (pairs / 2)
    c = 2 / (3 + skewness) - log(2) / log(3)
    k = 7.859 * c + 2.9554 * c**2
    scale = pairs / 2 * k / ((1 - 2**-k) * gamma(1 + k))
    location = x.mean() - scale * (1 - gamma(1 + k)) / k
    expected = [location + scale / k * (1 - (-log(1 - p)) ** k) for p in (0.05, 0.1)]
    result = calculate_aep(_create_years(values), [5, 10])
    np.testing.assert_allclose(result.aep_q_max, expected)
    assert result.aep_q_max_years.values.tolist() == [41, 41]
    assert result.aep.attrs["units"] == "%"


def test_lowest_values_mirror_the_highest() -> None:
    values = np.random.default_rng(2).gumbel(20, 5, 40)
    high = calculate_aep(_create_years(values, "degC"), [5, 50])
    low = calculate_aep(_create_years(-values, "degC"), [5, 50], is_lowest=True)
    np.testing.assert_allclose(low.aep_q_max, -high.aep_q_max)
    assert low.aep_q_max[0] < low.aep_q_max[1]


def test_low_flow_level_is_not_negative() -> None:
    values = np.array([0.0, 0.1, 0.2, 5, 9] * 6)
    result = calculate_aep(_create_years(values), [1], is_lowest=True)
    assert result.aep_q_max.item() == 0


def test_too_few_years_give_nan() -> None:
    values = np.random.default_rng(3).gumbel(500, 150, 21)
    values[4] = np.nan
    assert calculate_aep(_create_years(values), [5]).aep_q_max.notnull().all()
    values[5] = np.nan
    result = calculate_aep(_create_years(values), [5])
    assert result.aep_q_max.isnull().all()
    assert result.aep_q_max_years.item() == 19


def test_nearly_equal_float32_years() -> None:
    values = np.array([40] * 18 + [39.999996] * 2, "float32")
    result = calculate_aep(_create_years(values, "degC"), [1, 50])
    np.testing.assert_allclose(result.aep_q_max, 40, atol=1e-4)


def test_years_that_differ_by_rounding() -> None:
    values = np.array([10.0] * 19 + [10.000000000000002])
    result = calculate_aep(_create_years(values), [5, 10])
    np.testing.assert_allclose(result.aep_q_max, 10)


def test_equal_years_give_their_value() -> None:
    result = calculate_aep(_create_years(np.full(30, 7.0)), [1, 50])
    assert result.aep_q_max.values.tolist() == [7, 7]


def test_period_limits_the_years() -> None:
    values = np.random.default_rng(4).gumbel(500, 150, 60)
    result = calculate_aep(_create_years(values), [5], (1991, 2015))
    expected = calculate_aep(_create_years(values[10:35]), [5])
    np.testing.assert_allclose(result.aep_q_max, expected.aep_q_max)
    assert result.aep_q_max_years.item() == 25
    with pytest.raises(ValueError, match="1970-2000"):
        calculate_aep(_create_years(values), [5], (1970, 2000))
    with pytest.raises(ValueError, match="2010-1990"):
        calculate_aep(_create_years(values), [5], (2010, 1990))


def test_two_values_in_a_year_are_rejected() -> None:
    months = pd.date_range("2000-01-01", periods=24, freq="MS")
    flow = xr.DataArray(
        np.arange(24.0), {"time": months}, name="q_max", attrs={"units": "m3 s-1"}
    )
    with pytest.raises(ValueError, match="one value a year"):
        calculate_aep(flow, [5])


@pytest.mark.parametrize("units", ["K", "", None])
def test_unknown_units_are_rejected(units: str | None) -> None:
    yearly = _create_years(np.full(20, -5.0)).assign_attrs(units=units)
    with pytest.raises(ValueError, match="needs units"):
        calculate_aep(yearly, [5], is_lowest=True)


def test_dask_gives_the_same_levels() -> None:
    values = np.random.default_rng(5).gumbel(500, 150, (40, 3))
    yearly = _create_years(values[:, 0]).expand_dims(cell=3, axis=1).copy(data=values)
    started: list[object] = []
    with Callback(start=started.append):
        lazy = calculate_aep(yearly.chunk(time=7, cell=2), [5, 10])
    assert not started
    assert lazy.aep_q_max.chunks is not None
    xr.testing.assert_allclose(lazy.compute(), calculate_aep(yearly, [5, 10]))


@pytest.mark.parametrize("name", ["tnn", "txn", "q_min", "q7min", "q30min"])
def test_name_of_a_yearly_minimum_chooses_the_low_tail(name: str) -> None:
    values = np.random.default_rng(6).gumbel(20, 5, 40)
    yearly = _create_years(values, "degC").rename(name)
    expected = calculate_aep(yearly, [5], is_lowest=True)
    xr.testing.assert_identical(calculate_aep(yearly, [5]), expected)
    highest = calculate_aep(yearly, [5], is_lowest=False)
    assert highest[f"aep_{name}"].item() > values.mean() > expected[f"aep_{name}"].item()


@pytest.mark.parametrize("name", ["txx", "tnx", "rx1day", "q3max", "tasmin", None])
def test_other_names_use_the_high_tail(name: str | None) -> None:
    values = np.random.default_rng(7).gumbel(20, 5, 40)
    yearly = _create_years(values, "degC").rename(name)
    expected = calculate_aep(yearly, [5], is_lowest=False)
    xr.testing.assert_identical(calculate_aep(yearly, [5]), expected)


@pytest.mark.parametrize(("name", "expected"), [(None, "aep_yearly"), (0, "aep_0")])
def test_result_of_unnamed_years_has_a_clear_name(name: int | None, expected: str) -> None:
    result = calculate_aep(_create_years(np.arange(30.0)).rename(name), [5])
    assert list(result.data_vars) == [expected, f"{expected}_years"]


@pytest.mark.parametrize("time", [None, range(1981, 2011)])
def test_years_without_dates_are_rejected(time: range | None) -> None:
    yearly = _create_years(np.arange(30.0)).drop_vars("time")
    if time is not None:
        yearly = yearly.assign_coords(time=list(time))
    with pytest.raises(ValueError, match="no dates on the time axis"):
        calculate_aep(yearly, [5])


@pytest.mark.parametrize("percent", [0, 100, 150, -5, np.nan])
def test_percent_must_be_a_probability(percent: float) -> None:
    with pytest.raises(ValueError, match="percent must lie between 0 and 100"):
        calculate_aep(_create_years(np.arange(30.0)), [5, percent])


def test_infinite_year_is_not_a_valid_year() -> None:
    values = np.arange(20.0)
    values[3] = np.inf
    result = calculate_aep(_create_years(values), [5])
    assert result.aep_q_max.isnull().all()
    assert result.aep_q_max_years.item() == 19
