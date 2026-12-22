"""Run climate index calculations and write results with a reproducibility manifest."""

import importlib.metadata
import json
import platform
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import xarray as xr

from climflow.config import (
    HOURLY_VARIABLES,
    INDEX_VARIABLES,
    FlowDurationConfig,
    HeatIndexConfig,
    HotDaysConfig,
    IndexConfig,
    RunConfig,
    SpiConfig,
    load_config,
)
from climflow.indices.drought import calculate_spi, calculate_sri
from climflow.indices.humidity import (
    calculate_heat_index,
    calculate_hurs_mean,
    calculate_vpd,
)
from climflow.indices.precipitation import calculate_rx5day
from climflow.indices.streamflow import (
    calculate_bfi,
    calculate_flow_duration,
    calculate_q7min,
    calculate_q95,
    calculate_q_max,
    calculate_q_mean,
)
from climflow.indices.temperature import (
    calculate_dtr,
    calculate_hot_days,
    calculate_tn10p,
    calculate_tnn,
    calculate_tx90p,
    calculate_txx,
)
from climflow.quality import check_reference_coverage
from climflow.readers import read_dataset

_TRACKED_PACKAGES = (
    "climflow",
    "xclim",
    "climate-indices",
    "xarray",
    "numpy",
)


# Indices without options, grouped by the arguments that follow the input data.
_YEARLY_INDICES: dict[str, Callable[..., xr.Dataset]] = {
    "rx5day": calculate_rx5day,
    "txx": calculate_txx,
    "tnn": calculate_tnn,
    "dtr": calculate_dtr,
    "q_mean": calculate_q_mean,
    "q_max": calculate_q_max,
    "q7min": calculate_q7min,
    "q95": calculate_q95,
    "bfi": calculate_bfi,
}
_MONTHLY_INDICES: dict[str, Callable[..., xr.Dataset]] = {
    "hurs_mean": calculate_hurs_mean,
    "vpd": calculate_vpd,
}
_PERCENTILE_INDICES: dict[str, Callable[..., xr.Dataset]] = {
    "tx90p": calculate_tx90p,
    "tn10p": calculate_tn10p,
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
    first = "time" if "time" in dataset.dims else "exceedance"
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
    if input_format != "netcdf":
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
    if isinstance(index, HotDaysConfig):
        return calculate_hot_days(dataset["tasmax"], index.threshold, month)
    if isinstance(index, HeatIndexConfig):
        return calculate_heat_index(
            dataset["tas"], dataset["hurs"], index.threshold, month, **hourly
        )
    if isinstance(index, FlowDurationConfig):
        return calculate_flow_duration(dataset["q"], index.exceedance)
    if index.id in _YEARLY_INDICES:
        return _YEARLY_INDICES[index.id](*inputs, month)
    if index.id in _MONTHLY_INDICES:
        return _MONTHLY_INDICES[index.id](*inputs, **hourly)
    return _compute_reference_index(inputs[0], index, cfg)


def _compute_reference_index(
    da: xr.DataArray, index: IndexConfig, cfg: RunConfig
) -> xr.Dataset:
    if cfg.reference_period is None:
        raise ValueError(f"Index {index.id!r} requires 'reference_period'.")
    if isinstance(index, SpiConfig):
        calculate = calculate_spi if index.id == "spi" else calculate_sri
        return calculate(da, index.scales, cfg.reference_period)
    return _PERCENTILE_INDICES[index.id](da, cfg.reference_period, cfg.year_start_month)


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
    staging_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=output_dir.parent)
    )
    try:
        output_files: list[str] = []
        extension = ".nc" if cfg.input.format == "netcdf" else ".csv"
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
