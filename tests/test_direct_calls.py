"""Value rules hold when index functions are called directly from Python."""

from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import climate_indicate as ci
from climate_indicate.indices.drought import calculate_monthly_total, calculate_spi
from climate_indicate.indices.precipitation import calculate_rx_nday

calculate_rx5day = partial(calculate_rx_nday, days=5)

Index = Callable[[xr.DataArray], xr.DataArray | xr.Dataset]


def _calculate_spi(pr: xr.DataArray) -> xr.Dataset:
    return calculate_spi(pr, [1], (1981, 2010))


INDICES: list[Index] = [calculate_monthly_total, calculate_rx5day, _calculate_spi]


def _create_rain() -> xr.DataArray:
    time = xr.date_range("1981-01-01", "2010-12-31", freq="D")
    rain = np.random.default_rng(7).gamma(2, 3, size=time.size)
    return xr.DataArray(
        rain, coords={"time": time}, dims="time", attrs={"units": "mm d-1"}
    )


@pytest.mark.parametrize("index", INDICES)
@pytest.mark.parametrize("use_dask", [False, True])
@pytest.mark.parametrize("bad", [-99, np.inf, 3001])
def test_bad_value_raises(index: Index, use_dask: bool, bad: float) -> None:
    pr = _create_rain()
    pr[10] = bad
    if use_dask:
        pr = pr.chunk({"time": 1000})
    with pytest.raises(ValueError, match=r"precipitation .*outside -0\.01 to 3000"):
        index(pr).compute()


def test_tiny_negative_becomes_zero() -> None:
    pr = _create_rain()
    pr[:31] = 0
    pr[3] = -0.005
    assert calculate_monthly_total(pr)[0] == 0


@pytest.mark.parametrize("index", INDICES)
def test_empty_axis_raises(index: Index) -> None:
    with pytest.raises(ValueError, match="daily"):
        index(_create_rain()[:0])


def _create_daily(value: float, units: str, name: str | None = None) -> xr.DataArray:
    time = xr.date_range("2001-01-01", "2001-12-31", freq="D")
    values = np.full(time.size, value)
    return xr.DataArray(values, {"time": time}, "time", name, {"units": units})


@pytest.mark.parametrize("name", ["TXx", "TXX", "max", "tx90p"])
def test_unknown_temperature_extreme_is_rejected(name: Any) -> None:
    with pytest.raises(ValueError, match=f"one of txx, txn, tnx, tnn, got '{name}'"):
        ci.calculate_temperature_extreme(_create_daily(30, "degC"), name=name)


@pytest.mark.parametrize("name", ["TX90P", "tx95p", "txx"])
def test_unknown_percentile_index_is_rejected(name: Any) -> None:
    with pytest.raises(ValueError, match=f"tx90p, tx10p, tn90p, tn10p, got '{name}'"):
        ci.calculate_percentile_days(_create_daily(30, "degC"), (2001, 2001), name=name)


def _calculate_vpd(tas: xr.DataArray) -> xr.Dataset:
    return ci.calculate_vpd(tas, _create_daily(80, "%", "hurs"))


def _calculate_heat_index(tas: xr.DataArray) -> xr.Dataset:
    return ci.calculate_heat_index(tas, _create_daily(80, "%", "hurs"))


def _use_hourly_heat_index(hourly: xr.DataArray) -> xr.Dataset:
    tas, hurs = _create_daily(30, "degC", "tas"), _create_daily(80, "%", "hurs")
    return ci.calculate_heat_index(tas, hurs, heat_index_hourly=hourly)


@pytest.mark.parametrize(
    ("index", "expected", "wrong"),
    [
        (partial(ci.calculate_temperature_extreme, name="txx"), "tasmax", "tasmin"),
        (partial(ci.calculate_temperature_extreme, name="tnx"), "tasmin", "tasmax"),
        (partial(ci.calculate_percentile_days, reference_period=(2001, 2001), name="tx10p"), "tasmax", "tas"),
        (partial(ci.calculate_percentile_days, reference_period=(2001, 2001), name="tn90p"), "tasmin", "tasmax"),
        (partial(ci.calculate_wsdi, reference_period=(2001, 2001)), "tasmax", "tasmin"),
        (partial(ci.calculate_csdi, reference_period=(2001, 2001)), "tasmin", "tasmax"),
        (ci.calculate_hot_days, "tasmax", "tasmin"),
        (ci.calculate_hot_spell, "tasmax", "tas"),
        (ci.calculate_cold_days, "tas", "tasmin"),
        (ci.calculate_tropical_nights, "tasmin", "tasmax"),
        (_calculate_vpd, "tas", "tasmax"),
        (_calculate_heat_index, "tas", "tasmin"),
        (_use_hourly_heat_index, "heat_index_hourly", "tasmax"),
    ],
)  # fmt: skip
def test_array_named_after_another_variable_is_rejected(
    index: Index, expected: str, wrong: str
) -> None:
    with pytest.raises(ValueError, match=f"Expected {expected}, got {wrong}"):
        index(_create_daily(30, "degC", wrong))
    right = index(_create_daily(30, "degC", expected))
    for name in (None, "t2m"):
        xr.testing.assert_identical(index(_create_daily(30, "degC", name)), right)


def test_swapped_arguments_of_dtr_are_rejected() -> None:
    tasmin, tasmax = _create_daily(20, "degC", "tasmin"), _create_daily(30, "degC", "tasmax")
    with pytest.raises(ValueError, match="Expected tasmin, got tasmax"):
        ci.calculate_dtr(tasmax, tasmin)
    assert ci.calculate_dtr(tasmin, tasmax).dtr.item() == 10


def test_highest_rain_on_record_is_accepted() -> None:
    # About 1825 mm fell in one day on Reunion in 1966.
    pr = _create_daily(1825, "mm d-1", "pr")
    assert ci.calculate_rx_nday(pr, days=1).rx1day.item() == 1825


@pytest.mark.parametrize(
    "function",
    [
        ci.calculate_prcptot,
        ci.calculate_hot_days,
        ci.calculate_hurs_mean,
        ci.calculate_q_mean,
        ci.standardize_daily_time,
        ci.standardize_precipitation,
        partial(ci.calculate_aep, percent=[5]),
    ],
)
@pytest.mark.parametrize(
    "wrong", [np.ones(365), pd.Series(np.ones(365)), [1.0], None]
)
def test_input_must_be_an_xarray_array(function: Any, wrong: Any) -> None:
    name = type(wrong).__name__
    with pytest.raises(TypeError, match=rf"Expected an xarray\.DataArray, got {name}$"):
        function(wrong)


def test_whole_dataset_is_rejected_with_its_variables() -> None:
    warm = _create_daily(30, "degC")
    data: Any = xr.Dataset({"tasmax": warm, "tasmin": warm - 9})
    with pytest.raises(TypeError, match="got Dataset; choose one of tasmax, tasmin$"):
        ci.calculate_hot_days(data)


def test_unit_and_axis_errors_name_the_function_that_helps() -> None:
    with pytest.raises(ValueError, match="'degC', got 'K'; standardize_temperature"):
        ci.calculate_hot_days(_create_daily(300, "K"))
    with pytest.raises(ValueError, match="'%', got '1'; standardize_humidity"):
        ci.calculate_hurs_mean(_create_daily(0.8, "1"))
    with pytest.raises(ValueError, match="'mm d-1', got 'mm'; standardize_precipitation"):
        ci.calculate_prcptot(_create_daily(3, "mm"))
    # standardize_temperature would reject a Heat Index above 60 degC.
    warm, hurs = _create_daily(30, "degC"), _create_daily(80, "%")
    with pytest.raises(ValueError, match="'degC', got 'K'; standardize_hourly_summary"):
        ci.calculate_heat_index(
            warm, hurs, heat_index_hourly=_create_daily(335, "K")
        ).compute()
    gap = _create_daily(30, "degC").drop_sel(time="2001-05-05")
    with pytest.raises(ValueError, match="daily time axis; standardize_daily_time"):
        ci.calculate_hot_days(gap)


@pytest.mark.parametrize("threshold", [np.nan, np.inf])
def test_threshold_must_be_finite(threshold: float) -> None:
    warm, hurs = _create_daily(30, "degC"), _create_daily(80, "%")
    calls: list[Callable[[], xr.Dataset]] = [
        lambda: ci.calculate_hot_days(warm, threshold),
        lambda: ci.calculate_hot_spell(warm, threshold),
        lambda: ci.calculate_cold_days(warm, threshold),
        lambda: ci.calculate_tropical_nights(warm, threshold),
        lambda: ci.calculate_heat_index(warm, hurs, threshold),
        lambda: ci.calculate_rain_days(_create_daily(30, "mm d-1"), [10, threshold]),
    ]
    for call in calls:
        with pytest.raises(ValueError, match=f"must be finite, got .*{threshold}"):
            call()
    with pytest.raises(ValueError, match="must be finite, got nothing"):
        ci.calculate_rain_days(_create_daily(30, "mm d-1"), [])


@pytest.mark.parametrize("value", [0.95, 0, 100])
def test_percentage_is_not_a_fraction(value: Any) -> None:
    # 0.95 for 95 gave the other end of the distribution: 1480 mm instead of 300 mm.
    message = f"at least 1 and below 100, got {value}$"
    with pytest.raises(ValueError, match=f"percentile must be {message}"):
        ci.calculate_heavy_rain(
            _create_daily(30, "mm d-1"), (2001, 2001), percentile=value
        )
    with pytest.raises(ValueError, match=f"percent must be {message}"):
        ci.calculate_q_exceeded(_create_daily(30, "m3 s-1"), percent=value)


def test_result_keeps_the_link_to_its_map_projection() -> None:
    tasmin = _create_daily(20, "degC", "tasmin")
    tasmin.attrs.update(grid_mapping="crs", long_name="Daily minimum temperature")
    projected = tasmin.assign_coords(crs=0)
    result = ci.calculate_temperature_extreme(projected, name="tnn").tnn
    assert result.attrs == {"units": "degC", "grid_mapping": "crs"}
    rain = _create_rain().assign_coords(crs=0).assign_attrs(grid_mapping="crs")
    result = ci.calculate_spi_drought(rain, 1, (1981, 2010)).spi_drought_lowest
    assert result.attrs == {"units": "1", "grid_mapping": "crs"}
    # Without the coordinate, or as a list, the attribute would name nothing.
    result = ci.calculate_temperature_extreme(
        projected.assign_attrs(grid_mapping=["crs"]), name="tnn"
    ).tnn
    assert result.attrs == {"units": "degC"}
    result = ci.calculate_temperature_extreme(tasmin, name="tnn").tnn
    assert result.attrs == {"units": "degC"}
