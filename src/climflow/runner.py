"""Run climate index calculations and write results with a reproducibility manifest."""

import importlib.metadata
import json
import platform
import shutil
import tempfile
from pathlib import Path
from typing import Any

import xarray as xr

from climflow.config import IndexConfig, RunConfig, Rx5dayConfig, SpiConfig, load_config
from climflow.indices.drought import calculate_spi
from climflow.indices.precipitation import calculate_rx5day
from climflow.quality import check_reference_coverage
from climflow.readers import read_dataset

_TRACKED_PACKAGES = (
    "climflow",
    "xclim",
    "climate-indices",
    "xarray",
    "numpy",
)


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
    frame = (
        dataset.reset_coords(drop=True)
        .to_dataframe(dim_order=("time", "station"))
        .reset_index()
    )
    frame["time"] = frame["time"].map(_format_date)
    frame["station"] = frame["station"].astype(str)
    frame[["time", "station", *var_names]].to_csv(path, index=False, na_rep="")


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
    if isinstance(index, Rx5dayConfig):
        return calculate_rx5day(dataset["pr"], year_start_month=cfg.year_start_month)
    if not isinstance(index, SpiConfig):
        raise NotImplementedError(f"Index {index.id!r} is not implemented.")
    if cfg.reference_period is None:
        raise ValueError("Index 'spi' requires 'reference_period'.")
    return calculate_spi(dataset["pr"], index.scales, cfg.reference_period)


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
    committed = False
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
        committed = True
    finally:
        if not committed and staging_dir.exists():
            shutil.rmtree(staging_dir)
    return output_dir / "manifest.json"
