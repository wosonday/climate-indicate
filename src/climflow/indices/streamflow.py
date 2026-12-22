"""Streamflow indices: yearly flows, flow duration curve and base flow index."""

from collections.abc import Sequence

import numpy as np
import xarray as xr

from climflow.quality import (
    YEAR_START_FREQS,
    check_daily_axis,
    check_units,
    count_missing_days,
    validate_discharge_values,
)

MAX_MISSING_DAYS_PER_YEAR = 15
MIN_VALID_SHARE = 0.8
BLOCK_DAYS = 5
TURNING_FACTOR = 0.9
MIN_BASE_FLOW_SHARE = 0.9


def _prepare_discharge(q: xr.DataArray) -> xr.DataArray:
    check_daily_axis(q)
    check_units(q, "m3 s-1")
    return validate_discharge_values(q)


def _build_yearly_result(
    name: str, values: xr.DataArray, missing: xr.DataArray
) -> xr.Dataset:
    kept = values.where(missing <= MAX_MISSING_DAYS_PER_YEAR)
    return xr.Dataset(
        {name: kept.assign_attrs(units="m3 s-1"), f"{name}_missing_days": missing}
    )


def _exceeded_flow(values: xr.DataArray, percent: list[float]) -> xr.DataArray:
    """Flow exceeded a given percentage of the time, with Weibull positions m/(n+1)."""
    return values.quantile(
        [1 - p / 100 for p in percent], dim="time", method="weibull", skipna=True
    )


def calculate_q_mean(q: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute yearly mean discharge."""
    q = _prepare_discharge(q)
    freq = YEAR_START_FREQS[year_start_month - 1]
    missing = count_missing_days(q, freq)
    return _build_yearly_result("q_mean", q.resample(time=freq).mean(), missing)


def calculate_q_max(q: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute yearly highest daily discharge."""
    q = _prepare_discharge(q)
    freq = YEAR_START_FREQS[year_start_month - 1]
    missing = count_missing_days(q, freq)
    return _build_yearly_result("q_max", q.resample(time=freq).max(), missing)


def calculate_q7min(q: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute yearly lowest 7-day mean discharge; a window belongs to its last day."""
    q = _prepare_discharge(q)
    freq = YEAR_START_FREQS[year_start_month - 1]
    missing = count_missing_days(q, freq)
    weekly = q.rolling(time=7, min_periods=7).mean()
    return _build_yearly_result("q7min", weekly.resample(time=freq).min(), missing)


def calculate_q95(q: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute the discharge exceeded on 95% of the days of each year."""
    q = _prepare_discharge(q)
    if q.chunks is not None:
        q = q.chunk(time=-1)
    freq = YEAR_START_FREQS[year_start_month - 1]
    missing = count_missing_days(q, freq)
    q95 = q.resample(time=freq).map(
        lambda year: _exceeded_flow(year, [95]).isel(quantile=0, drop=True)
    )
    return _build_yearly_result("q95", q95, missing)


def calculate_flow_duration(q: xr.DataArray, exceedance: Sequence[float]) -> xr.Dataset:
    """Compute the flow duration curve of the whole record.

    exceedance lists percentages of time. Less than 80% valid days gives NaN.
    """
    q = _prepare_discharge(q)
    if q.chunks is not None:
        q = q.chunk(time=-1)
    share = q.notnull().mean("time")
    curve = _exceeded_flow(q, list(exceedance)).where(share >= MIN_VALID_SHARE)
    curve = curve.rename(quantile="exceedance").assign_coords(
        exceedance=("exceedance", list(exceedance), {"units": "%"})
    )
    return xr.Dataset(
        {
            "flow_duration": curve.assign_attrs(units="m3 s-1"),
            "flow_duration_valid_fraction": share.broadcast_like(curve)
            .transpose(*curve.dims)
            .assign_attrs(units="1"),
        }
    )


def separate_base_flow(q: np.ndarray) -> np.ndarray:
    """Return daily base flow by smoothed minima (Institute of Hydrology; Gustard et al., 1992).

    The record is cut into 5-day blocks. A block minimum is a turning point when 0.9
    times its value is below both neighbours. Base flow is linear between turning points
    and never above the flow. It is NaN outside them and across blocks with missing days.
    """
    base = np.full(q.size, np.nan)
    count = q.size // BLOCK_DAYS
    if count < 3:
        return base
    blocks = q[: count * BLOCK_DAYS].reshape(count, BLOCK_DAYS)
    minima = blocks.min(axis=1)  # NaN when a day is missing
    reduced = TURNING_FACTOR * minima[1:-1]
    turning = 1 + np.flatnonzero((reduced < minima[:-2]) & (reduced < minima[2:]))
    if turning.size < 2:
        return base
    days = turning * BLOCK_DAYS + blocks[turning].argmin(axis=1)
    inside = np.arange(days[0], days[-1] + 1)
    base[inside] = np.minimum(np.interp(inside, days, minima[turning]), q[inside])
    gaps = np.concatenate([[0], np.cumsum(np.isnan(minima))])
    for left, right in zip(
        range(turning.size - 1), range(1, turning.size), strict=True
    ):
        if gaps[turning[right]] > gaps[turning[left]]:
            base[days[left] + 1 : days[right]] = np.nan
    return base


def calculate_bfi(q: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute yearly base flow index: base flow volume over total flow volume.

    Only days with a defined base flow enter both sums; a year needs them on 90% of its
    days.
    """
    q = _prepare_discharge(q)
    if q.chunks is not None:
        q = q.chunk(time=-1)
    base = xr.apply_ufunc(
        separate_base_flow,
        q.astype(float),
        input_core_dims=[["time"]],
        output_core_dims=[["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    ).transpose(*q.dims)
    freq = YEAR_START_FREQS[year_start_month - 1]
    undefined = count_missing_days(base, freq)
    days = undefined + base.notnull().resample(time=freq).sum()
    total = q.where(base.notnull()).resample(time=freq).sum()
    ratio = base.resample(time=freq).sum() / total.where(total > 0)
    kept = ratio.where(undefined <= (1 - MIN_BASE_FLOW_SHARE) * days)
    return xr.Dataset(
        {"bfi": kept.assign_attrs(units="1"), "bfi_undefined_days": undefined}
    )
