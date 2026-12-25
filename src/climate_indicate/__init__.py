"""Climate indices from daily station and gridded data.

prepare takes pandas, NumPy and xarray data; read_stations, read_station_table,
read_netcdf and read_zarr take files. Pass the variables to the calculate_* functions.
find_suspicious_days lists station temperatures to look at first.
"""

import logging
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import import_module
from threading import RLock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from climate_indicate.indices.drought import (
        calculate_monthly_total,
        calculate_spi,
        calculate_spi_drought,
        calculate_sri,
        calculate_sri_drought,
    )
    from climate_indicate.indices.humidity import (
        calculate_heat_index,
        calculate_hurs_mean,
        calculate_vpd,
    )
    from climate_indicate.indices.precipitation import (
        calculate_cdd,
        calculate_cwd,
        calculate_heavy_rain,
        calculate_prcptot,
        calculate_rain_days,
        calculate_rx_nday,
        calculate_sdii,
    )
    from climate_indicate.indices.return_levels import (
        calculate_aep,
    )
    from climate_indicate.indices.streamflow import (
        calculate_bfi,
        calculate_flashiness,
        calculate_flow_duration,
        calculate_high_flow,
        calculate_low_flow,
        calculate_q_exceeded,
        calculate_q_highest,
        calculate_q_lowest,
        calculate_q_mean,
    )
    from climate_indicate.indices.temperature import (
        calculate_cold_days,
        calculate_csdi,
        calculate_dtr,
        calculate_hot_days,
        calculate_hot_spell,
        calculate_percentile_days,
        calculate_temperature_extreme,
        calculate_tropical_nights,
        calculate_wsdi,
    )
    from climate_indicate.preparation import prepare
    from climate_indicate.quality import (
        standardize_daily_time,
        standardize_discharge,
        standardize_hourly_summary,
        standardize_humidity,
        standardize_precipitation,
        standardize_temperature,
    )
    from climate_indicate.readers import (
        read_netcdf,
        read_station_table,
        read_stations,
        read_zarr,
    )
    from climate_indicate.suspicious_days import find_suspicious_days

__all__ = [
    "calculate_aep",
    "calculate_bfi",
    "calculate_cdd",
    "calculate_cold_days",
    "calculate_csdi",
    "calculate_cwd",
    "calculate_dtr",
    "calculate_flashiness",
    "calculate_flow_duration",
    "calculate_heat_index",
    "calculate_heavy_rain",
    "calculate_high_flow",
    "calculate_hot_days",
    "calculate_hot_spell",
    "calculate_hurs_mean",
    "calculate_low_flow",
    "calculate_monthly_total",
    "calculate_percentile_days",
    "calculate_prcptot",
    "calculate_q_exceeded",
    "calculate_q_highest",
    "calculate_q_lowest",
    "calculate_q_mean",
    "calculate_rain_days",
    "calculate_rx_nday",
    "calculate_sdii",
    "calculate_spi",
    "calculate_spi_drought",
    "calculate_sri",
    "calculate_sri_drought",
    "calculate_temperature_extreme",
    "calculate_tropical_nights",
    "calculate_vpd",
    "calculate_wsdi",
    "find_suspicious_days",
    "prepare",
    "read_netcdf",
    "read_station_table",
    "read_stations",
    "read_zarr",
    "standardize_daily_time",
    "standardize_discharge",
    "standardize_hourly_summary",
    "standardize_humidity",
    "standardize_precipitation",
    "standardize_temperature",
]

_MODULES = {
    "indices.drought": (
        "calculate_monthly_total",
        "calculate_spi",
        "calculate_spi_drought",
        "calculate_sri",
        "calculate_sri_drought",
    ),
    "indices.humidity": (
        "calculate_heat_index",
        "calculate_hurs_mean",
        "calculate_vpd",
    ),
    "indices.precipitation": (
        "calculate_cdd",
        "calculate_cwd",
        "calculate_heavy_rain",
        "calculate_prcptot",
        "calculate_rain_days",
        "calculate_rx_nday",
        "calculate_sdii",
    ),
    "indices.return_levels": (
        "calculate_aep",
    ),
    "indices.streamflow": (
        "calculate_bfi",
        "calculate_flashiness",
        "calculate_flow_duration",
        "calculate_high_flow",
        "calculate_low_flow",
        "calculate_q_exceeded",
        "calculate_q_highest",
        "calculate_q_lowest",
        "calculate_q_mean",
    ),
    "indices.temperature": (
        "calculate_cold_days",
        "calculate_csdi",
        "calculate_dtr",
        "calculate_hot_days",
        "calculate_hot_spell",
        "calculate_percentile_days",
        "calculate_temperature_extreme",
        "calculate_tropical_nights",
        "calculate_wsdi",
    ),
    "preparation": ("prepare",),
    "quality": (
        "standardize_daily_time",
        "standardize_discharge",
        "standardize_hourly_summary",
        "standardize_humidity",
        "standardize_precipitation",
        "standardize_temperature",
    ),
    "readers": (
        "read_netcdf",
        "read_station_table",
        "read_stations",
        "read_zarr",
    ),
    "suspicious_days": ("find_suspicious_days",),
}
_SOURCES = {name: module for module, names in _MODULES.items() for name in names}

# Two threads in quiet_imports at once could leave the pint logger at ERROR.
_QUIET_LOCK = RLock()


@contextmanager
def quiet_imports() -> Iterator[None]:
    """Hide the unit and plotting notices that xclim prints when imported."""
    pint_logger = logging.getLogger("pint")
    with _QUIET_LOCK:
        previous_level = pint_logger.level
        pint_logger.setLevel(logging.ERROR)
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"Import\(s\) unavailable to set up matplotlib support",
                    category=UserWarning,
                )
                yield
        finally:
            pint_logger.setLevel(previous_level)


def __getattr__(name: str) -> object:
    """Load a public function on first use, because xclim is slow to import."""
    if name not in _SOURCES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    with quiet_imports():
        module = import_module(f"{__name__}.{_SOURCES[name]}")
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
