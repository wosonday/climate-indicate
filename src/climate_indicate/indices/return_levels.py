"""Values with a given annual exceedance probability (AEP), from yearly extremes."""

import re
from collections.abc import Sequence
from math import log

import numpy as np
import xarray as xr
from scipy.special import gamma
from scipy.stats import genextreme

from climate_indicate.indices.common import gather_time, set_units
from climate_indicate.quality import check_dates

MIN_YEARS = 20
_GUMBEL_LIMIT = 1e-6
_YEARLY_MINIMA = re.compile(r"tnn|txn|q_min|q\d+min")


def calculate_l_moments(values: np.ndarray) -> tuple[float, float, float]:
    """Return the mean, L-scale and L-skewness (unbiased; Hosking & Wallis, 1997)."""
    x = np.sort(values)
    n = x.size
    i = np.arange(n)
    b0 = x.mean()
    b1 = (i / (n - 1) * x).mean()
    b2 = (i * (i - 1) / ((n - 1) * (n - 2)) * x).mean()
    scale = 2 * b1 - b0
    skewness = (6 * b2 - 6 * b1 + b0) / scale if scale > 0 else 0.0
    return float(b0), float(scale), float(skewness)


def fit_gev(values: np.ndarray) -> tuple[float, float, float]:
    """Fit a GEV by L-moments: location, scale and shape (Hosking: k > 0 is bounded)."""
    mean, l_scale, skewness = calculate_l_moments(values)
    c = 2 / (3 + skewness) - log(2) / log(3)
    k = 7.8590 * c + 2.9554 * c**2
    if abs(k) < _GUMBEL_LIMIT:
        scale = l_scale / log(2)
        return mean - np.euler_gamma * scale, scale, 0.0
    scale = l_scale * k / ((1 - 2**-k) * gamma(1 + k))
    return mean - scale * (1 - gamma(1 + k)) / k, scale, k


def _calculate_levels(
    values: np.ndarray, percent: Sequence[float], *, is_lowest: bool
) -> np.ndarray:
    values = values[np.isfinite(values)].astype(float)
    if values.size < MIN_YEARS:
        return np.full(len(percent), np.nan)
    if np.ptp(values) == 0:
        return np.full(len(percent), values[0])
    sign = -1 if is_lowest else 1
    # Centred values keep small differences between years.
    centre = np.median(values)
    location, scale, shape = fit_gev(sign * (values - centre))
    levels = genextreme.isf(np.array(percent) / 100, shape, location, scale)
    return centre + sign * levels


def calculate_aep(
    yearly: xr.DataArray,
    percent: Sequence[float],
    period: tuple[int, int] | None = None,
    *,
    is_lowest: bool | None = None,
) -> xr.Dataset:
    """Compute the yearly extreme with each annual probability in percent.

    A 5% AEP is exceeded on average once in 20 years. With is_lowest the probability
    is that of a year at or below the value. By default the name of yearly decides:
    tnn, txn, q_min, q7min and the like are lowest values, all others highest. The GEV
    is fitted by L-moments to the years in period, named by the year they start in, or
    to all years. Fewer than 20 valid years give NaN.
    """
    check_dates(yearly)
    if not all(0 < value < 100 for value in percent):
        raise ValueError(f"percent must lie between 0 and 100, got {list(percent)}")
    units = yearly.attrs.get("units")
    if units not in ("degC", "mm", "m3 s-1"):
        raise ValueError(f"AEP needs units degC, mm or m3 s-1, got {units!r}")
    if yearly.time.dt.year.to_index().has_duplicates:
        raise ValueError("AEP needs one value a year")
    if period is not None:
        start, end = period
        years = yearly.time.dt.year
        if start > end or start < years.min() or end > years.max():
            raise ValueError(f"Data must cover the AEP period {start}-{end}")
        yearly = yearly.sel(time=(years >= start) & (years <= end))
    name = "yearly" if yearly.name is None else str(yearly.name)
    if is_lowest is None:
        is_lowest = _YEARLY_MINIMA.fullmatch(name) is not None
    yearly = gather_time(yearly.where(np.isfinite(yearly)))
    levels = xr.apply_ufunc(
        _calculate_levels,
        yearly,
        kwargs={"percent": percent, "is_lowest": is_lowest},
        input_core_dims=[["time"]],
        output_core_dims=[["aep"]],
        vectorize=True,
        dask="parallelized",
        dask_gufunc_kwargs={"output_sizes": {"aep": len(percent)}},
        output_dtypes=[float],
    )
    if units != "degC":
        levels = levels.clip(min=0)  # rain and flow
    order = ["aep", *(dim for dim in yearly.dims if dim != "time")]
    levels = levels.assign_coords(aep=("aep", list(percent), {"units": "%"}))
    levels = set_units(levels.transpose(*order), units)
    count = yearly.notnull().sum("time").broadcast_like(levels).transpose(*order)
    return xr.Dataset(
        {f"aep_{name}": levels, f"aep_{name}_years": set_units(count, "years")}
    )
