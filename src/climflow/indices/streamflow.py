"""Streamflow indices: yearly flows, flow duration curve and base flow index."""

from collections.abc import Sequence

import numpy as np
import xarray as xr

from climflow.indices.common import (
    MAX_MISSING_DAYS_PER_YEAR,
    THRESHOLD_MARGIN,
    build_yearly_result,
    calculate_reference_quantile,
    count_run_length,
    find_run_starts,
    gather_time,
)
from climflow.quality import (
    check_daily_axis,
    check_units,
    count_missing_days,
    get_year_start_freq,
    validate_discharge_values,
)

MIN_VALID_SHARE = 0.8
BLOCK_DAYS = 5
TURNING_FACTOR = 0.9 * (1 - 1e-6)  # the margin keeps ties in float32 data too
MAX_UNDEFINED_PERCENT = 10
LEAST_FLOW = 1e-9  # m3/s; a smaller threshold is rounding error on dry days
EVENT_GAP_DAYS = 5  # days without exceedance between two separate events
_MILLION_M3_PER_DAY = 86_400 / 1e6  # from m3/s


def _prepare_discharge(q: xr.DataArray) -> xr.DataArray:
    check_daily_axis(q)
    check_units(q, "m3 s-1")
    return validate_discharge_values(q).astype(float)


def _exceeded_flow(values: xr.DataArray, percent: list[float]) -> xr.DataArray:
    """Flow exceeded a given percentage of the time, with Weibull positions m/(n+1)."""
    return values.quantile(
        [1 - p / 100 for p in percent], dim="time", method="weibull", skipna=True
    )


def calculate_q_mean(q: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute yearly mean discharge."""
    q = _prepare_discharge(q)
    freq = get_year_start_freq(year_start_month)
    missing = count_missing_days(q, freq)
    return build_yearly_result(
        {"q_mean": (q.resample(time=freq).mean(), "m3 s-1")}, missing
    )


def calculate_q_max(q: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute yearly highest daily discharge."""
    q = _prepare_discharge(q)
    freq = get_year_start_freq(year_start_month)
    missing = count_missing_days(q, freq)
    return build_yearly_result(
        {"q_max": (q.resample(time=freq).max(), "m3 s-1")}, missing
    )


def calculate_q7min(q: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute yearly lowest 7-day mean discharge; a window belongs to its last day."""
    q = _prepare_discharge(q)
    freq = get_year_start_freq(year_start_month)
    missing = count_missing_days(q, freq)
    weekly = q.rolling(time=7, min_periods=7).mean()
    return build_yearly_result(
        {"q7min": (weekly.resample(time=freq).min(), "m3 s-1")}, missing
    )


def calculate_q_min(q: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute yearly lowest daily discharge."""
    q = _prepare_discharge(q)
    freq = get_year_start_freq(year_start_month)
    missing = count_missing_days(q, freq)
    lowest = q.resample(time=freq).min()
    return build_yearly_result({"q_min": (lowest, "m3 s-1")}, missing)


def calculate_q30min(q: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute yearly lowest 30-day mean discharge; a window belongs to its last day."""
    q = _prepare_discharge(q)
    freq = get_year_start_freq(year_start_month)
    missing = count_missing_days(q, freq)
    lowest = q.rolling(time=30).mean().resample(time=freq).min()
    return build_yearly_result({"q30min": (lowest, "m3 s-1")}, missing)


def calculate_q3max(q: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute yearly highest 3-day mean discharge; a window belongs to its last day."""
    q = _prepare_discharge(q)
    freq = get_year_start_freq(year_start_month)
    missing = count_missing_days(q, freq)
    highest = q.rolling(time=3).mean().resample(time=freq).max()
    return build_yearly_result({"q3max": (highest, "m3 s-1")}, missing)


def calculate_q7max(q: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute yearly highest 7-day mean discharge; a window belongs to its last day."""
    q = _prepare_discharge(q)
    freq = get_year_start_freq(year_start_month)
    missing = count_missing_days(q, freq)
    highest = q.rolling(time=7).mean().resample(time=freq).max()
    return build_yearly_result({"q7max": (highest, "m3 s-1")}, missing)


def _calculate_yearly_exceeded_flow(
    q: xr.DataArray, percent: int, year_start_month: int
) -> xr.Dataset:
    q = gather_time(_prepare_discharge(q))
    freq = get_year_start_freq(year_start_month)
    missing = count_missing_days(q, freq)
    flow = q.resample(time=freq).map(
        lambda year: _exceeded_flow(year, [percent]).isel(quantile=0, drop=True)
    )
    return build_yearly_result({f"q{percent}": (flow, "m3 s-1")}, missing)


def calculate_q95(q: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute the discharge exceeded on 95% of the days of each year."""
    return _calculate_yearly_exceeded_flow(q, 95, year_start_month)


def calculate_q90(q: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute the discharge exceeded on 90% of the days of each year."""
    return _calculate_yearly_exceeded_flow(q, 90, year_start_month)


def calculate_q10(q: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute the discharge exceeded on 10% of the days of each year."""
    return _calculate_yearly_exceeded_flow(q, 10, year_start_month)


def calculate_q5(q: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute the discharge exceeded on 5% of the days of each year."""
    return _calculate_yearly_exceeded_flow(q, 5, year_start_month)


def calculate_flashiness(q: xr.DataArray, year_start_month: int = 1) -> xr.Dataset:
    """Compute the Richards-Baker index: summed day-to-day change over summed flow.

    Only days whose previous day is also valid count, in both sums.
    """
    q = _prepare_discharge(q)
    freq = get_year_start_freq(year_start_month)
    change = abs(q - q.shift(time=1))
    total = q.where(change.notnull()).resample(time=freq).sum()
    ratio = change.resample(time=freq).sum() / total.where(total > 0)
    return build_yearly_result(
        {"flashiness": (ratio, "1")}, count_missing_days(q, freq)
    )


def _calculate_flow_events(
    q: xr.DataArray,
    reference_period: tuple[int, int],
    exceedance: float,
    year_start_month: int,
    *,
    is_high: bool,
) -> xr.Dataset:
    q = _prepare_discharge(q)
    freq = get_year_start_freq(year_start_month)
    threshold = calculate_reference_quantile(
        q, reference_period, (100 - exceedance) / 100
    )
    threshold = threshold.where(~(threshold < LEAST_FLOW), 0)
    sign = 1 if is_high else -1
    beyond = sign * (q - threshold)
    is_event = beyond > THRESHOLD_MARGIN * threshold
    yearly = {
        "days": is_event.resample(time=freq).sum(),
        "events": find_run_starts(is_event, EVENT_GAP_DAYS).resample(time=freq).sum(),
        "spell": count_run_length(is_event).resample(time=freq).max(),
        "volume": beyond.where(is_event).resample(time=freq).sum()
        * _MILLION_M3_PER_DAY,
    }
    units = {"days": "d", "events": "1", "spell": "d", "volume": "1e6 m3"}
    name = "high_flow" if is_high else "low_flow"
    has_threshold = threshold.notnull()
    result = build_yearly_result(
        {
            f"{name}_{key}": (values.where(has_threshold), units[key])
            for key, values in yearly.items()
        },
        count_missing_days(q, freq),
    ).rename({f"{name}_days_missing_days": f"{name}_missing_days"})
    limit = threshold.broadcast_like(yearly["days"]).transpose(*yearly["days"].dims)
    return result.assign({f"{name}_threshold": limit.assign_attrs(units="m3 s-1")})


def calculate_high_flow(
    q: xr.DataArray,
    reference_period: tuple[int, int],
    exceedance: float = 5.0,
    year_start_month: int = 1,
) -> xr.Dataset:
    """Describe floods: flow above the one exceeded on exceedance % of reference days.

    Yearly days, separate events (5 days or more apart, counted where they start),
    longest run of days, and volume above the threshold.
    """
    return _calculate_flow_events(
        q, reference_period, exceedance, year_start_month, is_high=True
    )


def calculate_low_flow(
    q: xr.DataArray,
    reference_period: tuple[int, int],
    exceedance: float = 95.0,
    year_start_month: int = 1,
) -> xr.Dataset:
    """Describe streamflow drought: flow below the one exceeded on exceedance % of days.

    The same yearly columns as calculate_high_flow; volume is the deficit.
    """
    return _calculate_flow_events(
        q, reference_period, exceedance, year_start_month, is_high=False
    )


def calculate_flow_duration(q: xr.DataArray, exceedance: Sequence[float]) -> xr.Dataset:
    """Compute the flow duration curve of the whole record.

    exceedance lists percentages of time. Less than 80% valid days between the first
    and last valid day of a station gives NaN.
    """
    q = _prepare_discharge(q)
    q = gather_time(q)
    # A station counts from its own first to last valid day.
    valid = q.notnull()
    counts = valid.cumsum("time")
    total = valid.sum("time")
    span = (counts > 0).sum("time") - (counts == total).sum("time") + 1
    share = (total / span).where(total > 0, 0)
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

    The record is cut into 5-day blocks from its first valid day. A block minimum is a
    turning point when 0.9 times its value is not above either neighbour, so a dry block
    always is one. Base flow is linear between turning points
    and never above the flow. It is NaN outside them and across blocks with missing days.
    """
    base = np.full(q.size, np.nan)
    valid = np.flatnonzero(np.isfinite(q))
    first = valid[0] if valid.size else q.size
    count = (q.size - first) // BLOCK_DAYS
    if count < 3:
        return base
    blocks = q[first : first + count * BLOCK_DAYS].reshape(count, BLOCK_DAYS)
    minima = blocks.min(axis=1)  # NaN when a day is missing
    reduced = TURNING_FACTOR * minima[1:-1]
    turning = 1 + np.flatnonzero((reduced <= minima[:-2]) & (reduced <= minima[2:]))
    if turning.size < 2:
        return base
    days = first + turning * BLOCK_DAYS + blocks[turning].argmin(axis=1)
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

    Only days with a defined base flow enter both sums. A year needs them on 90% of its
    days, and at most 15 missing days of flow.
    """
    q = _prepare_discharge(q)
    q = gather_time(q)
    base = xr.apply_ufunc(
        separate_base_flow,
        q,
        input_core_dims=[["time"]],
        output_core_dims=[["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    ).transpose(*q.dims)
    freq = get_year_start_freq(year_start_month)
    missing = count_missing_days(q, freq)
    undefined = count_missing_days(base, freq)
    days = undefined + base.notnull().resample(time=freq).sum()
    total = q.where(base.notnull()).resample(time=freq).sum()
    ratio = base.resample(time=freq).sum() / total.where(total > 0)
    kept = ratio.where(
        (missing <= MAX_MISSING_DAYS_PER_YEAR)
        & (100 * undefined <= MAX_UNDEFINED_PERCENT * days)
    )
    return xr.Dataset(
        {
            "bfi": kept.assign_attrs(units="1"),
            "bfi_missing_days": missing,
            "bfi_undefined_days": undefined,
        }
    )
