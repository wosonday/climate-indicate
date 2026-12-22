from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from climflow.config import SpiConfig, load_config


def _base_config() -> dict[str, Any]:
    return {
        "input": {
            "format": "csv",
            "path": "weather/",
            "metadata": "stations.csv",
            "variable": "precip",
            "units": "mm d-1",
        },
        "year_start_month": 1,
        "reference_period": [1981, 2010],
        "indices": [
            {"id": "rx5day"},
            {"id": "spi", "scales": [1, 3]},
        ],
        "output": {"path": "results/"},
    }


def _write_config(tmp_path: Path, data: dict[str, Any]) -> Path:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return config_path


def test_paths_resolve_from_config_folder(tmp_path: Path) -> None:
    cfg = load_config(_write_config(tmp_path, _base_config()))
    assert cfg.input.format == "csv"
    assert cfg.input.path == tmp_path / "weather"
    assert cfg.input.metadata == tmp_path / "stations.csv"
    assert cfg.output.path == tmp_path / "results"
    assert cfg.reference_period == (1981, 2010)
    assert isinstance(cfg.indices[1], SpiConfig)
    assert cfg.indices[1].scales == [1, 3]


def test_unknown_key_rejected(tmp_path: Path) -> None:
    data = _base_config()
    data["indicies"] = data.pop("indices")
    cfg_path = _write_config(tmp_path, data)
    with pytest.raises(ValidationError):
        load_config(cfg_path)


def test_spi_requires_reference_period(tmp_path: Path) -> None:
    data = _base_config()
    del data["reference_period"]
    cfg_path = _write_config(tmp_path, data)
    with pytest.raises(ValidationError, match="reference_period"):
        load_config(cfg_path)


def test_rx5day_alone_needs_no_reference_period(tmp_path: Path) -> None:
    data = _base_config()
    del data["reference_period"]
    data["indices"] = [{"id": "rx5day"}]
    cfg = load_config(_write_config(tmp_path, data))
    assert cfg.reference_period is None
    assert len(cfg.indices) == 1


def test_reference_period_under_30_years_rejected(tmp_path: Path) -> None:
    data = _base_config()
    data["reference_period"] = [1991, 2010]
    cfg_path = _write_config(tmp_path, data)
    with pytest.raises(ValidationError, match="30"):
        load_config(cfg_path)


@pytest.mark.parametrize("missing_key", ["units", "metadata"])
def test_csv_requires_units_and_metadata(tmp_path: Path, missing_key: str) -> None:
    data = _base_config()
    del data["input"][missing_key]
    cfg_path = _write_config(tmp_path, data)
    with pytest.raises(ValidationError, match=missing_key):
        load_config(cfg_path)


@pytest.mark.parametrize("scale", [2, 24])
def test_unsupported_scale_rejected(tmp_path: Path, scale: int) -> None:
    data = _base_config()
    data["indices"] = [{"id": "rx5day"}, {"id": "spi", "scales": [scale]}]
    cfg_path = _write_config(tmp_path, data)
    with pytest.raises(ValidationError):
        load_config(cfg_path)


def test_duplicate_index_rejected(tmp_path: Path) -> None:
    data = _base_config()
    data["indices"] = [{"id": "rx5day"}, {"id": "rx5day"}]
    cfg_path = _write_config(tmp_path, data)
    with pytest.raises(ValidationError):
        load_config(cfg_path)
