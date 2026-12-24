"""Normalize climate variables and measure daily data coverage."""

from collections.abc import Hashable
from datetime import timedelta
from tokenize import TokenError

import numpy as np
import pandas as pd
import xarray as xr
from pint import Unit
from pint.errors import PintError
from xclim.core.units import convert_units_to, pint2cfunits, units2pint

_MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC"
YEAR_START_FREQS = tuple(f"YS-{month}" for month in _MONTHS.split())
DATE_INDEXES = (pd.DatetimeIndex, xr.CFTimeIndex)


def get_year_start_freq(year_start_month: int) -> str:
    """Return the yearly resampling frequency that starts in the given month."""
    if not 1 <= year_start_month <= 12:
        raise ValueError(
            f"year_start_month must be between 1 and 12, got {year_start_month}"
        )
    return YEAR_START_FREQS[year_start_month - 1]


# These share the unit degC, so only the name of an array tells them apart.
_TEMPERATURES = ("tasmax", "tasmin", "tas", "heat_index_hourly")
_TEMPERATURE_RANGE = (-90, 60)
TEMPERATURE_MARGIN = 1e-4  # degC; kelvin in float32 has steps of 3e-5
_HUMIDITY_RANGE = (0, 105)
# The record is about 1825 mm in a day; more means wrong units or a missing-value code.
_RAIN_RANGE = (-0.01, 3000)
_DEGREES = {"lat", "lon", "latitude", "longitude"}
# Degrees, about 10 m; longitudes in float32 have steps of 3e-5.
_POSITION_MARGIN = 1e-4
# The largest river, the Amazon, stays below 400 000 m3/s.
_DISCHARGE_RANGE = (0, 400_000)
# Units and plausible range of daily values made from hourly data.
_HOURLY_RULES = {
    "vpd_hourly": ("kPa", 0.0, 20.0),
    "heat_index_hourly": ("degC", -90.0, 100.0),
}


def check_array(da: object) -> None:
    """Require an xarray array, the input of all index functions."""
    if isinstance(da, xr.DataArray):
        return
    hint = "; prepare makes one from daily pandas or NumPy data"
    if isinstance(da, xr.Dataset):
        hint = f"; choose one of {', '.join(map(str, da.data_vars))}"
    raise TypeError(f"Expected an xarray.DataArray, got {type(da).__name__}{hint}")


def _parse_units(
    units: str, name: str, target: str, *, has_fallback: bool = False, hint: str = ""
) -> Unit | None:
    try:  # boundary: parse
        parsed = units2pint(units)
    except (PintError, ValueError, TokenError) as error:
        if has_fallback:
            return None
        raise ValueError(f"Invalid {name} units {units!r}{hint}") from error
    contexts = ("hydro",) if name == "pr" else ()
    if name == "pr" and parsed.is_compatible_with(units2pint("mm"), *contexts):
        parsed /= units2pint("d")  # an amount is the total of its day
    if not units.strip() or not parsed.is_compatible_with(
        units2pint(target), *contexts
    ):
        raise ValueError(f"Invalid {name} units {units!r}")
    return parsed


def _convert_units(
    da: xr.DataArray, name: str, target: str, declared_units: str | None
) -> tuple[xr.DataArray, bool]:
    """Resolve source units and report whether the source already uses the target."""
    check_array(da)
    file_units = da.attrs.get("units")
    declared = (
        _parse_units(declared_units, name, target)
        if declared_units is not None
        else None
    )
    hint = (
        f'; give them if the data have none: units="{target}" in prepare, '
        f'{name}=("name in file", "{target}") in read_netcdf, units: "{target}" in YAML'
    )
    parsed = None
    if isinstance(file_units, str) and file_units.strip():
        parsed = _parse_units(
            file_units, name, target, has_fallback=declared is not None, hint=hint
        )
        if parsed is not None and declared is not None and parsed != declared:
            raise ValueError(
                f"{name}: file units {file_units} conflict with declared units "
                f"{declared_units}"
            )
    source = parsed if parsed is not None else declared
    if source is None:
        raise ValueError(f"Missing {name} units{hint}")
    da = da.assign_attrs(units=pint2cfunits(source))
    converted = convert_units_to(
        da, target, context="hydro" if name == "pr" else "none"
    )
    return converted.rename(name).assign_attrs(units=target), source == units2pint(
        target
    )


def _check_values(da: xr.DataArray, errors: dict[str, xr.DataArray]) -> None:
    """Reduce all checks together, retaining station IDs for diagnostics."""
    checks = xr.Dataset(
        {
            message: mask.any(dim=[dim for dim in mask.dims if dim != "station"])
            for message, mask in errors.items()
        }
    ).compute()
    for message, mask in errors.items():
        invalid = checks[message]
        if not invalid.any():
            continue
        text = message
        if "station" in da.dims:
            stations = da["station"].isel(station=invalid).values
            text += f" at stations {', '.join(map(str, stations))}"
        if "time" in mask.dims and set(mask.dims) <= {"time", "station"}:
            is_wrong = mask.any([dim for dim in mask.dims if dim != "time"])
            first = mask["time"].values[is_wrong.values][0]
            text += f", first on {str(first)[:10]}"
        raise ValueError(text)


def _check_range(da: xr.DataArray, limits: tuple[float, float], message: str) -> None:
    low, high = limits
    _check_values(da, {message.format(low, high): (da < low) | (da > high)})


def standardize_precipitation(
    da: xr.DataArray, declared_units: str | None = None
) -> xr.DataArray:
    """Convert to mm d-1 and reject values outside -0.01 to 3000 mm d-1.

    An amount, such as mm or kg m-2, is the total of its day.
    """
    pr, _ = _convert_units(da, "pr", "mm d-1", declared_units)
    _check_range(pr, _RAIN_RANGE, "Found precipitation (pr) outside {} to {} mm d-1")
    return pr.clip(min=0, keep_attrs=True)


def standardize_temperature(
    da: xr.DataArray, name: str, declared_units: str | None = None
) -> xr.DataArray:
    """Convert temperature to degC and check the range during reading."""
    temp, _ = _convert_units(da, name, "degC", declared_units)
    _check_range(temp, _TEMPERATURE_RANGE, f"{name} outside {{}} to {{}} degC")
    return temp


def _find_fractions(hurs: xr.DataArray) -> xr.DataArray:
    """Mark each station or cell with humidity that never exceeds 1.5%."""
    # One by one, because a good series must not hide a bad one.
    return hurs.notnull().any(dim="time") & ~(hurs > 1.5).any(dim="time")


def standardize_humidity(
    da: xr.DataArray, declared_units: str | None = None
) -> xr.DataArray:
    """Convert humidity to percent and reject likely mislabeled fractions."""
    hurs, is_percent = _convert_units(da, "hurs", "%", declared_units)
    low, high = _HUMIDITY_RANGE
    errors = {f"hurs outside {low} to {high}%": (hurs < low) | (hurs > high)}
    if is_percent:
        errors["hurs values never exceed 1.5% and may be fractions"] = _find_fractions(hurs)
    _check_values(hurs, errors)
    return hurs.clip(max=100, keep_attrs=True)


def standardize_hourly_summary(
    da: xr.DataArray, name: str, declared_units: str | None = None
) -> xr.DataArray:
    """Convert daily VPD or Heat Index made from hourly data and check the range."""
    units, low, high = _HOURLY_RULES[name]
    values, _ = _convert_units(da, name, units, declared_units)
    _check_range(values, (low, high), f"{name} outside {{:g}} to {{:g}} {units}")
    return values


def validate_hourly_summary(da: xr.DataArray, name: str) -> xr.DataArray:
    """Check units, days and range; lazy input raises when computed."""
    units, low, high = _HOURLY_RULES[name]
    check_daily_axis(da)
    check_units(da, units)
    check_variable(da, name)
    return _validate_range(da, low, high, f"{name} ({units})")


def validate_rain_values(pr: xr.DataArray) -> xr.DataArray:
    """Reject impossible rain and set tiny negatives to 0; lazy input raises when computed."""
    checked = _validate_range(pr, *_RAIN_RANGE, "precipitation (mm d-1)")
    return checked.clip(min=0, keep_attrs=True)


def standardize_discharge(
    da: xr.DataArray, declared_units: str | None = None
) -> xr.DataArray:
    """Convert discharge to m3 s-1 and reject impossible values."""
    q, _ = _convert_units(da, "q", "m3 s-1", declared_units)
    _check_range(q, _DISCHARGE_RANGE, "Found discharge (q) outside {} to {} m3 s-1")
    return q


def validate_discharge_values(q: xr.DataArray) -> xr.DataArray:
    """Reject impossible discharge; lazy input raises when computed."""
    return _validate_range(q, *_DISCHARGE_RANGE, "discharge (m3 s-1)")


def _validate_range_block(
    values: np.ndarray, low: float, high: float, label: str
) -> np.ndarray:
    if ((values < low) | (values > high)).any():
        raise ValueError(f"Found {label} outside {low:g} to {high:g}")
    return values


def _validate_range(
    da: xr.DataArray, low: float, high: float, label: str
) -> xr.DataArray:
    return xr.apply_ufunc(
        _validate_range_block,
        da,
        kwargs={"low": low, "high": high, "label": label},
        dask="parallelized",
        output_dtypes=[da.dtype],
        keep_attrs=True,
    )


def validate_temperature_values(da: xr.DataArray) -> xr.DataArray:
    """Reject temperatures outside -90 to 60 degC; lazy input raises when computed."""
    return _validate_range(da, *_TEMPERATURE_RANGE, "temperature (degC)")


def validate_humidity_values(hurs: xr.DataArray) -> xr.DataArray:
    """Reject humidity outside 0 to 105% and lower 100-105% to 100%."""
    checked = _validate_range(hurs, *_HUMIDITY_RANGE, "relative humidity (%)")
    return checked.clip(max=100, keep_attrs=True)


def _raise_for_fractions(values: np.ndarray, is_fraction: np.ndarray) -> np.ndarray:
    if is_fraction.any():
        raise ValueError(
            "hurs values never exceed 1.5% and may be fractions; if so, set their "
            "units to '1' and use prepare"
        )
    return values


def reject_fractions(result: xr.DataArray, hurs: xr.DataArray) -> xr.DataArray:
    """Return result, and raise when some of hurs looks like a fraction labelled %.

    For lazy input the check runs with the small result. If the daily values had to
    wait for it, all of them would stay in memory until the last day is read.
    """
    return xr.apply_ufunc(
        _raise_for_fractions,
        result,
        _find_fractions(hurs),
        dask="parallelized",
        output_dtypes=[result.dtype],
        keep_attrs=True,
    )


def check_daily_axis(pr: xr.DataArray) -> None:
    """Require consecutive daily timestamps in the source calendar."""
    check_array(pr)
    dates = pr.indexes.get("time")
    if (
        not isinstance(dates, DATE_INDEXES)
        or dates.empty
        or not np.all((dates[1:] - dates[:-1]) == timedelta(days=1))
    ):
        raise ValueError(
            "Expected a continuous daily time axis; prepare adds absent days as NaN"
        )


def check_variable(da: xr.DataArray, expected: str) -> None:
    """Reject an array named after another temperature; other names are accepted."""
    if da.name != expected and da.name in _TEMPERATURES:
        raise ValueError(
            f"Expected {expected}, got {da.name}; rename the array if it is the right one"
        )


def rename_cell_coordinates(da: xr.DataArray) -> xr.DataArray:
    """Call auxiliary cell coordinates lat and lon, so that grids can be compared."""
    aliases = {"latitude": "lat", "longitude": "lon"}
    return da.rename(
        {
            old: new
            for old, new in aliases.items()
            if old in da.coords and old not in da.dims and new not in da.coords
        }
    )


def _is_counter(labels: pd.Index) -> bool:
    """Tell whether labels only number the cells; those of a cut grid start anywhere."""
    if labels.dtype.kind not in "iuf":
        return False
    return bool(np.all(labels % 1 == 0) and np.all(np.diff(labels) == 1))


def _find_positions(da: xr.DataArray, located: set[Hashable]) -> set[str]:
    """Name the coordinates of cells without labels, except on located dimensions."""
    cells = {
        dim
        for dim in set(da.dims) - {"time"} - located
        if dim not in da.indexes
        or (dim not in _DEGREES and _is_counter(da.indexes[dim]))
    }
    return {
        str(name)
        for name, values in da.coords.items()
        if name not in da.indexes and cells & set(values.dims)
    }


def _is_same_coordinate(ours: xr.Variable, theirs: xr.Variable) -> bool:
    """Compare the values of a coordinate; only decimals may differ by rounding."""
    if ours.sizes != theirs.sizes:
        return False
    left = ours.values.ravel()
    right = theirs.transpose(*ours.dims).values.ravel()
    kinds = {left.dtype.kind, right.dtype.kind}
    if "f" not in kinds or not kinds <= set("iuf"):
        return pd.Index(left).equals(pd.Index(right))  # empty cells are equal here
    # Two cells of an axis can be closer than the margin.
    if isinstance(ours, xr.IndexVariable) and not np.array_equal(
        np.argsort(left, stable=True), np.argsort(right, stable=True)
    ):
        return False
    return np.allclose(left, right, rtol=0, atol=_POSITION_MARGIN, equal_nan=True)


def match_cells(first: xr.DataArray, second: xr.DataArray) -> xr.DataArray:
    """Return second with the positions of first; raise when they are other cells.

    Degrees may differ by rounding, because files hold them in 32 or 64 bits.
    """
    if set(first.dims) != set(second.dims):
        raise ValueError(
            f"Expected matching dimensions, got {first.dims} and {second.dims}"
        )
    one_sided = set(first.indexes) ^ set(second.indexes)
    if one_sided:
        raise ValueError(
            f"Only one input has labels on {', '.join(sorted(map(str, one_sided)))}; "
            "give them to both or to neither"
        )
    names = {*_DEGREES, "station"} & set(first.coords) & set(second.coords)
    # Latitude or longitude alone is not enough: a whole row of cells can share it.
    located = {*first.lat.dims, *first.lon.dims} if {"lat", "lon"} <= names else set()
    left, right = _find_positions(first, located), _find_positions(second, located)
    if left - right and right - left:
        raise ValueError(
            f"Cannot compare cells by {', '.join(sorted(left))} and "
            f"{', '.join(sorted(right))}; give the coordinates the same names or "
            "drop those that are not positions"
        )
    for name in sorted(names | left & right):
        ours = first[name].variable
        if not _is_same_coordinate(ours, second[name].variable):
            raise ValueError(f"Inputs have different {name!r} coordinates")
        # A level of a stacked grid cannot be replaced; it must be equal for xr.align.
        if not isinstance(first.indexes.get(name), pd.MultiIndex):
            second = second.assign_coords({name: ours})
    return second


def align_exact(
    first: xr.DataArray, second: xr.DataArray
) -> tuple[xr.DataArray, xr.DataArray]:
    """Require the same days and cells, including 2-D latitude and longitude."""
    first, second = rename_cell_coordinates(first), rename_cell_coordinates(second)
    first, second = xr.align(first, match_cells(first, second), join="exact")
    return first, second


def check_temperature_order(tasmax: xr.DataArray, tasmin: xr.DataArray) -> None:
    """Reject stations or cells where tasmax is below tasmin on most days."""
    present = tasmax.notnull() & tasmin.notnull()
    is_swapped = (tasmax < tasmin - TEMPERATURE_MARGIN).sum("time") > present.sum("time") / 2
    is_swapped = is_swapped.compute()
    if not is_swapped.any():
        return
    text = f"{int(is_swapped.sum())} cells"
    if is_swapped.dims == ("station",):
        text = f"stations {', '.join(map(str, tasmax.station.values[is_swapped]))}"
    raise ValueError(
        f"tasmax is below tasmin on most days at {text}; are the two swapped?"
    )


def check_reference_coverage(
    pr: xr.DataArray, reference_period: tuple[int, int]
) -> None:
    """Require the time axis to span both reference years in the source calendar."""
    start, end = reference_period
    dates = pr.indexes["time"]
    message = f"Data must cover the full reference period {start}-{end}"
    if not len(dates) or start > end:
        raise ValueError(message)
    first, last = dates[0], dates[-1]
    december_end = 30 if pr.time.dt.calendar == "360_day" else 31
    first_date = (first.year, first.month, first.day)
    last_date = (last.year, last.month, last.day)
    if first_date > (start, 1, 1) or last_date < (end, 12, december_end):
        raise ValueError(message)


def check_dates(da: xr.DataArray, source: str | None = None) -> None:
    """Require an array with dates on its time axis; source names it in errors."""
    check_array(da)
    source = source or str(da.name or "Input")
    dates = da.indexes.get("time")
    if not isinstance(dates, DATE_INDEXES) or dates.empty:
        raise ValueError(
            f"{source}: no dates on the time axis; make them with pd.to_datetime"
        )
    if isinstance(dates, pd.DatetimeIndex) and dates.tz is not None:
        raise ValueError(
            f"{source}: dates have a time zone; tz_localize(None) removes it"
        )
    if dates.hasnans:
        raise ValueError(f"{source}: empty date (NaT) on the time axis")


def standardize_daily_time(da: xr.DataArray) -> xr.DataArray:
    """Sort by day, reject duplicate dates and fill absent days with NaN."""
    check_dates(da)
    daily = da.assign_coords(time=da.time.dt.floor("D")).sortby("time")
    dates = daily.indexes["time"]
    duplicates = dates.duplicated()
    if duplicates.any():
        raise ValueError(f"Duplicate day {dates[duplicates][0]:%Y-%m-%d}")
    days = xr.date_range(
        start=dates[0],
        end=dates[-1],
        freq="D",
        calendar=daily.time.dt.calendar,
        use_cftime=isinstance(dates, xr.CFTimeIndex),
    )
    return daily.reindex(time=days)


def _count_days(da: xr.DataArray, freq: str) -> tuple[xr.DataArray, xr.DataArray]:
    """Return valid and calendar days in each full month or year."""
    if freq != "MS" and freq not in YEAR_START_FREQS:
        raise ValueError(f"Expected MS or YS-JAN through YS-DEC, got {freq}")
    valid = da.resample(time=freq).count().fillna(0)
    starts = valid.indexes["time"]
    # One extra boundary gives the full length of the last, possibly partial period.
    edges = xr.date_range(
        start=starts[0],
        periods=len(starts) + 1,
        freq=freq,
        calendar=da.time.dt.calendar,
        use_cftime=isinstance(starts, xr.CFTimeIndex),
    )
    expected = xr.DataArray(edges, dims="time").diff("time", label="lower").dt.days
    return valid, expected


def calculate_valid_fraction(da: xr.DataArray, freq: str) -> xr.DataArray:
    """Count valid days as a fraction of each full calendar month or year."""
    valid, expected = _count_days(da, freq)
    fraction = valid / expected
    fraction.attrs = {"units": "1"}
    return fraction


def count_missing_days(da: xr.DataArray, freq: str) -> xr.DataArray:
    """Count days without a value, including days outside a partial period."""
    valid, expected = _count_days(da, freq)
    missing = expected - valid
    missing.attrs = {"units": "d"}
    return missing


def check_units(da: xr.DataArray, expected: str) -> None:
    """Require units already converted by prepare or a reader."""
    units = da.attrs.get("units")
    if units != expected:
        raise ValueError(
            f"Expected units {expected!r}, got {units!r}; prepare converts them"
        )
