"""Run climate index calculations and write results with a reproducibility manifest."""

import importlib.metadata
import json
import platform
import shutil
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any
from uuid import uuid4

import xarray as xr

from climate_indicate.config import (
    HOURLY_VARIABLES,
    INDEX_VARIABLES,
    NEEDS_REFERENCE,
    AepConfig,
    IndexConfig,
    RunConfig,
    load_config,
)
from climate_indicate.indices.drought import (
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
from climate_indicate.indices.return_levels import calculate_aep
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
from climate_indicate.quality import check_reference_coverage
from climate_indicate.readers import read_dataset

_TRACKED_PACKAGES = (
    "climate-indicate",
    "xclim",
    "climate-indices",
    "xarray",
    "numpy",
    "scipy",
)
# Input up to this size in memory is loaded once; larger grids are read in blocks.
# Percentile indices need about 22 times the input: 3.2 GB at this limit.
MAX_LOADED_BYTES = 100_000_000

# The options of an index in the YAML have the names of the function arguments.
_INDICES: dict[str, Callable[..., xr.Dataset]] = {
    "rx1day": partial(calculate_rx_nday, days=1),
    "rx3day": partial(calculate_rx_nday, days=3),
    "rx5day": partial(calculate_rx_nday, days=5),
    "txx": partial(calculate_temperature_extreme, name="txx"),
    "txn": partial(calculate_temperature_extreme, name="txn"),
    "tnx": partial(calculate_temperature_extreme, name="tnx"),
    "tnn": partial(calculate_temperature_extreme, name="tnn"),
    "q_max": partial(calculate_q_highest, days=1),
    "q3max": partial(calculate_q_highest, days=3),
    "q7max": partial(calculate_q_highest, days=7),
    "q_min": partial(calculate_q_lowest, days=1),
    "q7min": partial(calculate_q_lowest, days=7),
    "q30min": partial(calculate_q_lowest, days=30),
    "q5": partial(calculate_q_exceeded, percent=5),
    "q10": partial(calculate_q_exceeded, percent=10),
    "q90": partial(calculate_q_exceeded, percent=90),
    "q95": partial(calculate_q_exceeded, percent=95),
    "dtr": calculate_dtr,
    "q_mean": calculate_q_mean,
    "bfi": calculate_bfi,
    "prcptot": calculate_prcptot,
    "sdii": calculate_sdii,
    "cdd": calculate_cdd,
    "cwd": calculate_cwd,
    "flashiness": calculate_flashiness,
    "rain_days": calculate_rain_days,
    "hot_days": calculate_hot_days,
    "hot_spell": calculate_hot_spell,
    "cold_days": calculate_cold_days,
    "tropical_nights": calculate_tropical_nights,
    "heat_index": calculate_heat_index,
    "hurs_mean": calculate_hurs_mean,
    "vpd": calculate_vpd,
    "flow_duration": calculate_flow_duration,
    "spi": calculate_spi,
    "sri": calculate_sri,
    "spi_drought": calculate_spi_drought,
    "sri_drought": calculate_sri_drought,
    "high_flow": calculate_high_flow,
    "low_flow": calculate_low_flow,
    "tx90p": partial(calculate_percentile_days, name="tx90p"),
    "tx10p": partial(calculate_percentile_days, name="tx10p"),
    "tn90p": partial(calculate_percentile_days, name="tn90p"),
    "tn10p": partial(calculate_percentile_days, name="tn10p"),
    "r95p": partial(calculate_heavy_rain, percentile=95),
    "r99p": partial(calculate_heavy_rain, percentile=99),
    "wsdi": calculate_wsdi,
    "csdi": calculate_csdi,
}
# Monthly results and the curve of the whole record do not depend on the year start.
_WITHOUT_YEARS = {"hurs_mean", "vpd", "spi", "sri", "flow_duration"}
# Yearly extremes whose probability is that of a low value.
_LOWEST_EXTREMES = {"aep_tnn", "aep_q7min", "aep_q30min"}


def _ensure_output_available(output_dir: Path) -> None:
    if not output_dir.exists():
        return
    if not output_dir.is_dir():
        raise FileExistsError(
            f"Output path exists and is not a directory: {output_dir}"
        )
    if any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")


def _format_date(value: Any) -> str:
    return f"{value:%Y-%m-%d}"


def _write_csv(dataset: xr.Dataset, path: Path) -> None:
    var_names = [str(name) for name in dataset.data_vars]
    first = next(str(dim) for dim in dataset.dims if dim != "station")
    frame = (
        dataset.reset_coords(drop=True)
        .to_dataframe(dim_order=(first, "station"))
        .reset_index()
    )
    if first == "time":
        frame["time"] = frame["time"].map(_format_date)
    frame["station"] = frame["station"].astype(str)
    frame[[first, "station", *var_names]].to_csv(path, index=False, na_rep="")


def _write_result(dataset: xr.Dataset, path: Path, input_format: str) -> None:
    if input_format == "csv":
        _write_csv(dataset, path)
    else:
        dataset.to_netcdf(path, engine="h5netcdf")


def _compute_index(
    dataset: xr.Dataset, index: IndexConfig, cfg: RunConfig
) -> xr.Dataset:
    inputs = [dataset[name] for name in INDEX_VARIABLES[index.id]]
    if isinstance(index, AepConfig):
        return _compute_aep(inputs, index, cfg.year_start_month)
    options = index.model_dump(exclude={"id"})
    if index.id in NEEDS_REFERENCE:
        options["reference_period"] = cfg.reference_period
    if index.id not in _WITHOUT_YEARS:
        options["year_start_month"] = cfg.year_start_month
    hourly = HOURLY_VARIABLES.get(index.id, "")
    if hourly in dataset:
        options[hourly] = dataset[hourly]
    return _INDICES[index.id](*inputs, **options)


def _compute_aep(
    inputs: list[xr.DataArray], index: AepConfig, month: int
) -> xr.Dataset:
    name = index.id.removeprefix("aep_")
    yearly = _INDICES[name](*inputs, year_start_month=month)[name]
    is_lowest = index.id in _LOWEST_EXTREMES
    return calculate_aep(yearly, index.percent, index.period, is_lowest=is_lowest)


def _collect_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for package in _TRACKED_PACKAGES:
        versions[package] = importlib.metadata.version(package)
    return versions


def _write_manifest(
    staging_dir: Path,
    cfg: RunConfig,
    output_files: list[str],
) -> None:
    manifest: dict[str, object] = {
        "status": "ok",
        "config": cfg.model_dump(mode="json"),
        "input_paths": {
            key: str(variable.path or cfg.input.path)
            for key, variable in cfg.input.variables.items()
        },
        "output_files": output_files,
        "versions": _collect_versions(),
    }
    (staging_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )


def run(config_path: Path) -> Path:
    """Run all configured climate indices and write outputs with a manifest."""
    cfg = load_config(config_path)
    output_dir = cfg.output.path
    _ensure_output_available(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # Not mkdtemp: it makes a private folder, and the results would stay private.
    staging_dir = output_dir.parent / f".{output_dir.name}.tmp-{uuid4().hex}"
    staging_dir.mkdir()
    try:
        output_files: list[str] = []
        extension = ".csv" if cfg.input.format == "csv" else ".nc"
        with read_dataset(cfg.input) as dataset:
            if dataset.nbytes <= MAX_LOADED_BYTES:
                dataset.load()
            if cfg.reference_period is not None:
                check_reference_coverage(dataset.time, cfg.reference_period)
            for index in cfg.indices:
                result = _compute_index(dataset, index, cfg)
                filename = f"{index.id}{extension}"
                _write_result(result, staging_dir / filename, cfg.input.format)
                output_files.append(filename)
        _write_manifest(staging_dir, cfg, output_files)
        _ensure_output_available(output_dir)
        if output_dir.exists():
            output_dir.rmdir()
        staging_dir.rename(output_dir)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
    return output_dir / "manifest.json"
