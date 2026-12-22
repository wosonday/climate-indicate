"""Run configuration schema and YAML loader."""

from pathlib import Path
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

SpiScale = Literal[1, 3, 6, 12]


class InputConfig(BaseModel):
    """Input dataset configuration."""

    model_config = ConfigDict(extra="forbid")

    format: Literal["csv", "netcdf"]
    path: Path
    metadata: Path | None = None
    variable: str
    units: str | None = None

    @model_validator(mode="after")
    def _validate_format_fields(self) -> Self:
        if self.format == "csv":
            if self.metadata is None:
                raise ValueError("CSV input requires 'metadata'.")
            if not self.units or not self.units.strip():
                raise ValueError("CSV input requires 'units'.")
        elif self.metadata is not None:
            raise ValueError("'metadata' is only supported for CSV input.")
        return self


class Rx5dayConfig(BaseModel):
    """Configuration for the Rx5day precipitation index."""

    model_config = ConfigDict(extra="forbid")

    id: Literal["rx5day"]


class SpiConfig(BaseModel):
    """Configuration for the Standardized Precipitation Index."""

    model_config = ConfigDict(extra="forbid")

    id: Literal["spi"]
    scales: list[SpiScale] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_scales(self) -> Self:
        if len(set(self.scales)) != len(self.scales):
            raise ValueError("SPI 'scales' must not contain duplicates.")
        return self


IndexConfig = Annotated[Rx5dayConfig | SpiConfig, Field(discriminator="id")]


class OutputConfig(BaseModel):
    """Output directory configuration."""

    model_config = ConfigDict(extra="forbid")

    path: Path


class RunConfig(BaseModel):
    """Top-level configuration for a climflow run."""

    model_config = ConfigDict(extra="forbid")

    input: InputConfig
    year_start_month: int = Field(default=1, ge=1, le=12)
    reference_period: tuple[int, int] | None = None
    indices: list[IndexConfig] = Field(min_length=1)
    output: OutputConfig

    @model_validator(mode="after")
    def _validate_run_rules(self) -> Self:
        if self.reference_period is not None:
            start_year, end_year = self.reference_period
            if end_year - start_year + 1 < 30:
                raise ValueError("reference_period must span at least 30 years.")

        ids = [index.id for index in self.indices]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate index ids are not allowed.")

        if "spi" in ids and self.reference_period is None:
            raise ValueError("Index 'spi' requires 'reference_period'.")
        return self


class _UniqueKeyLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects duplicate mapping keys."""

    def construct_mapping(
        self,
        node: yaml.MappingNode,
        deep: bool = False,
    ) -> dict[Any, Any]:
        mapping: dict[Any, Any] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in mapping:
                raise ValueError(f"Duplicate YAML key: {key}")
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def _resolve_path(raw_path: Path, base_dir: Path) -> Path:
    return (base_dir / raw_path).resolve()


def load_config(path: Path) -> RunConfig:
    """Load, validate, and resolve paths in a YAML run configuration file."""
    raw: object = yaml.load(
        path.read_text(encoding="utf-8"),
        Loader=_UniqueKeyLoader,
    )
    if not isinstance(raw, dict):
        raise ValueError("Configuration file must contain a YAML mapping.")

    config = RunConfig.model_validate(raw)
    base_dir = path.parent.absolute()
    resolved_input = config.input.model_copy(
        update={
            "path": _resolve_path(config.input.path, base_dir),
            "metadata": (
                _resolve_path(config.input.metadata, base_dir)
                if config.input.metadata is not None
                else None
            ),
        }
    )
    resolved_output = config.output.model_copy(
        update={"path": _resolve_path(config.output.path, base_dir)}
    )
    return config.model_copy(
        update={"input": resolved_input, "output": resolved_output}
    )
