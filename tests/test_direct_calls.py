"""Value rules hold when index functions are called directly from Python."""

from collections.abc import Callable
from functools import partial

import numpy as np
import pytest
import xarray as xr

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
@pytest.mark.parametrize(("bad", "message"), [(-99, "negative"), (np.inf, "infinite")])
def test_bad_value_raises(
    index: Index, use_dask: bool, bad: float, message: str
) -> None:
    pr = _create_rain()
    pr[10] = bad
    if use_dask:
        pr = pr.chunk({"time": 1000})
    with pytest.raises(ValueError, match=message):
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
