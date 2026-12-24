"""Steps shared by the yearly indices: spells, reference thresholds and results."""

import numpy as np
import xarray as xr

from climate_indicate.quality import check_reference_coverage

MAX_MISSING_DAYS_PER_YEAR = 15  # ETCCDI / RClimDex rule
MIN_REFERENCE_SHARE = 0.8
THRESHOLD_MARGIN = 1e-6  # interpolated percentiles have rounding errors


def check_threshold(*thresholds: float) -> None:
    """Reject NaN and infinity, which would count no day at all."""
    if not thresholds or not np.isfinite(thresholds).all():
        text = ", ".join(map(str, thresholds)) or "nothing"
        raise ValueError(f"A threshold must be finite, got {text}")


def check_percentage(name: str, value: float) -> None:
    """Reject 0.95 for 95, which would take the other end of the distribution."""
    if not 1 <= value < 100:
        raise ValueError(f"{name} must be at least 1 and below 100, got {value}")


def gather_time(da: xr.DataArray) -> xr.DataArray:
    """Put all days of a cell in one chunk, and split the cells to bound its size."""
    if da.chunks is None:
        return da
    return da.chunk({dim: -1 if dim == "time" else "auto" for dim in da.dims})


def set_units(da: xr.DataArray, units: str) -> xr.DataArray:
    """Leave units and the link to a map projection: the rest describes daily input."""
    link = {
        key: name
        for key, name in da.attrs.items()
        if key == "grid_mapping" and str(name) in da.coords
    }
    return da.drop_attrs(deep=False).assign_attrs(link, units=units)


def build_yearly_result(
    values: dict[str, tuple[xr.DataArray, str]], missing: xr.DataArray
) -> xr.Dataset:
    """Blank years with too many missing days; values maps a name to (data, units).

    The missing-day count is named after the first variable.
    """
    result = xr.Dataset(
        {
            name: set_units(data.where(missing <= MAX_MISSING_DAYS_PER_YEAR), units)
            for name, (data, units) in values.items()
        }
    )
    return result.assign({f"{next(iter(values))}_missing_days": missing})


def sum_windows(da: xr.DataArray, days: int) -> xr.DataArray:
    """Add up each window of full days, placed at its last day.

    Every window is summed on its own. A running sum is faster, but it carries the
    rounding error of a flood into all later windows.
    """
    if days == 1:
        return da
    windows = da.rolling(time=days).construct("_window_days")
    return windows.sum("_window_days", skipna=False)


def count_run_length(condition: xr.DataArray) -> xr.DataArray:
    """Count, at each step, the steps in a row up to it that meet the condition."""
    total = condition.cumsum("time")
    before = total.where(~condition).ffill("time").fillna(0)
    return total - before


def find_long_runs(condition: xr.DataArray, length: int) -> xr.DataArray:
    """Mark every step that lies in a run of at least length steps."""
    ends = condition.astype(float).rolling(time=length).sum() == length
    backward = ends.astype(float).isel(time=slice(None, None, -1))
    covered = backward.rolling(time=length, min_periods=1).max() > 0
    return covered.isel(time=slice(None, None, -1))


def find_run_starts(condition: xr.DataArray, gap: int) -> xr.DataArray:
    """Mark steps that meet the condition when none of the gap steps before does."""
    recent = condition.astype(float).rolling(time=gap + 1, min_periods=1).sum()
    return condition & (recent == 1)


def calculate_reference_quantile(
    da: xr.DataArray,
    reference_period: tuple[int, int],
    quantile: float,
    wet_threshold: float | None = None,
) -> xr.DataArray:
    """Return one quantile per cell from the days of the reference period.

    With wet_threshold only days at or above it count. Less than 80% valid days
    gives NaN.
    """
    check_reference_coverage(da, reference_period)
    start, end = reference_period
    reference = gather_time(da.sel(time=slice(f"{start:04d}", f"{end:04d}")))
    is_covered = reference.notnull().mean("time") >= MIN_REFERENCE_SHARE
    if wet_threshold is not None:
        reference = reference.where(reference >= wet_threshold)
    method = "weibull" if wet_threshold is None else "median_unbiased"
    threshold = reference.quantile(quantile, dim="time", method=method, skipna=True)
    return threshold.drop_vars("quantile").where(is_covered)
