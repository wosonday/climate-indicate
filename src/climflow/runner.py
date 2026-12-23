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

from climflow.config import (
    HOURLY_VARIABLES,
    INDEX_VARIABLES,
    AepConfig,
    ColdDaysConfig,
    DroughtConfig,
    FlowDurationConfig,
    FlowEventsConfig,
    HeatIndexConfig,
    HotDaysConfig,
    HotSpellConfig,
    IndexConfig,
    RainDaysConfig,
    RunConfig,
    SpiConfig,
    TropicalNightsConfig,
    load_config,
)
from climflow.indices.drought import (
    calculate_spi,
    calculate_spi_drought,
    calculate_sri,
    calculate_sri_drought,
)
from climflow.indices.humidity import (
    calculate_heat_index,
    calculate_hurs_mean,
    calculate_vpd,
)
from climflow.indices.precipitation import (
    calculate_cdd,
    calculate_cwd,
    calculate_heavy_rain,
    calculate_prcptot,
    calculate_rain_days,
    calculate_rx_nday,
    calculate_sdii,
)
from climflow.indices.return_levels import calculate_aep
from climflow.indices.streamflow import (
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
from climflow.indices.temperature import (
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
from climflow.quality import check_reference_coverage
from climflow.readers import read_dataset

_TRACKED_PACKAGES = (
    "climflow",
    "xclim",
    "climate-indices",
    "xarray",
    "numpy",
    "scipy",
)


# Indices without options, grouped by the arguments that follow the input data.
_YEARLY_INDICES: dict[str, Callable[..., xr.Dataset]] = {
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
}
_MONTHLY_INDICES: dict[str, Callable[..., xr.Dataset]] = {
    "hurs_mean": calculate_hurs_mean,
    "vpd": calculate_vpd,
}
_THRESHOLD_INDICES: dict[str, Callable[..., xr.Dataset]] = {
    "hot_days": calculate_hot_days,
    "hot_spell": calculate_hot_spell,
    "cold_days": calculate_cold_days,
    "tropical_nights": calculate_tropical_nights,
}
# Yearly extremes whose probability is that of a low value.
_LOWEST_EXTREMES = {"aep_tnn", "aep_q7min", "aep_q30min"}
_REFERENCE_INDICES: dict[str, Callable[..., xr.Dataset]] = {
    "tx90p": partial(calculate_percentile_days, name="tx90p"),
    "tx10p": partial(calculate_percentile_days, name="tx10p"),
    "tn90p": partial(calculate_percentile_days, name="tn90p"),
    "tn10p": partial(calculate_percentile_days, name="tn10p"),
    "r95p": partial(calculate_heavy_rain, percentile=95),
    "r99p": partial(calculate_heavy_rain, percentile=99),
    "wsdi": calculate_wsdi,
    "csdi": calculate_csdi,
}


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
    dataset: xr.Dataset,
    index: IndexConfig,
    cfg: RunConfig,
) -> xr.Dataset:
    inputs = [dataset[name] for name in INDEX_VARIABLES[index.id]]
    month = cfg.year_start_month
    name = HOURLY_VARIABLES.get(index.id, "")
    hourly = {name: dataset[name]} if name in dataset else {}
    if isinstance(
        index, HotDaysConfig | HotSpellConfig | ColdDaysConfig | TropicalNightsConfig
    ):
        return _THRESHOLD_INDICES[index.id](*inputs, index.threshold, month)
    if isinstance(index, HeatIndexConfig):
        return calculate_heat_index(
            dataset["tas"], dataset["hurs"], index.threshold, month, **hourly
        )
    if isinstance(index, RainDaysConfig | FlowDurationConfig | AepConfig):
        return _compute_listed_index(inputs, index, month)
    if index.id in _YEARLY_INDICES:
        return _YEARLY_INDICES[index.id](*inputs, month)
    if index.id in _MONTHLY_INDICES:
        return _MONTHLY_INDICES[index.id](*inputs, **hourly)
    return _compute_reference_index(inputs[0], index, cfg)


def _compute_listed_index(
    inputs: list[xr.DataArray],
    index: RainDaysConfig | FlowDurationConfig | AepConfig,
    month: int,
) -> xr.Dataset:
    """Compute an index given for a list of thresholds or probabilities."""
    if isinstance(index, RainDaysConfig):
        return calculate_rain_days(inputs[0], index.thresholds, month)
    if isinstance(index, FlowDurationConfig):
        return calculate_flow_duration(inputs[0], index.exceedance)
    name = index.id.removeprefix("aep_")
    yearly = _YEARLY_INDICES[name](*inputs, month)[name]
    is_lowest = index.id in _LOWEST_EXTREMES
    return calculate_aep(yearly, index.percent, index.period, is_lowest=is_lowest)


def _compute_reference_index(
    da: xr.DataArray, index: IndexConfig, cfg: RunConfig
) -> xr.Dataset:
    if cfg.reference_period is None:
        raise ValueError(f"Index {index.id!r} requires 'reference_period'.")
    if isinstance(index, SpiConfig):
        calculate = calculate_spi if index.id == "spi" else calculate_sri
        return calculate(da, index.scales, cfg.reference_period)
    month = cfg.year_start_month
    if isinstance(index, DroughtConfig):
        calculate = (
            calculate_spi_drought
            if index.id == "spi_drought"
            else calculate_sri_drought
        )
        return calculate(da, index.scale, cfg.reference_period, month)
    if isinstance(index, FlowEventsConfig) and index.exceedance is not None:
        calculate = (
            calculate_high_flow if index.id == "high_flow" else calculate_low_flow
        )
        return calculate(da, cfg.reference_period, index.exceedance, month)
    return _REFERENCE_INDICES[index.id](da, cfg.reference_period, month)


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
