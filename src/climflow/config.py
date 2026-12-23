"""Run configuration schema and YAML loader."""

from collections.abc import Hashable
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictInt,
    TypeAdapter,
    model_validator,
)

SpiScale = Annotated[
    Literal[1, 3, 6, 12], BeforeValidator(TypeAdapter(StrictInt).validate_python)
]
VariableName = Literal[
    "pr", "tasmax", "tasmin", "tas", "hurs", "vpd_hourly", "heat_index_hourly", "q"
]

INDEX_VARIABLES: dict[str, tuple[str, ...]] = {
    "rx5day": ("pr",),
    "spi": ("pr",),
    "txx": ("tasmax",),
    "hot_days": ("tasmax",),
    "tx90p": ("tasmax",),
    "tnn": ("tasmin",),
    "tn10p": ("tasmin",),
    "dtr": ("tasmin", "tasmax"),
    "hurs_mean": ("hurs",),
    "vpd": ("tas", "hurs"),
    "heat_index": ("tas", "hurs"),
    "q_mean": ("q",),
    "q_max": ("q",),
    "q7min": ("q",),
    "q95": ("q",),
    "bfi": ("q",),
    "flow_duration": ("q",),
    "sri": ("q",),
    "rx1day": ("pr",),
    "rx3day": ("pr",),
    "prcptot": ("pr",),
    "sdii": ("pr",),
    "rain_days": ("pr",),
    "cdd": ("pr",),
    "cwd": ("pr",),
    "r95p": ("pr",),
    "r99p": ("pr",),
    "spi_drought": ("pr",),
    "txn": ("tasmax",),
    "tnx": ("tasmin",),
    "tx10p": ("tasmax",),
    "tn90p": ("tasmin",),
    "wsdi": ("tasmax",),
    "csdi": ("tasmin",),
    "hot_spell": ("tasmax",),
    "cold_days": ("tas",),
    "tropical_nights": ("tasmin",),
    "q_min": ("q",),
    "q30min": ("q",),
    "q3max": ("q",),
    "q7max": ("q",),
    "q5": ("q",),
    "q10": ("q",),
    "q90": ("q",),
    "flashiness": ("q",),
    "high_flow": ("q",),
    "low_flow": ("q",),
    "sri_drought": ("q",),
    "aep_rx1day": ("pr",),
    "aep_rx3day": ("pr",),
    "aep_rx5day": ("pr",),
    "aep_txx": ("tasmax",),
    "aep_tnn": ("tasmin",),
    "aep_q_max": ("q",),
    "aep_q3max": ("q",),
    "aep_q7max": ("q",),
    "aep_q7min": ("q",),
    "aep_q30min": ("q",),
}

# Daily values made from hourly data. They add columns next to the main result.
HOURLY_VARIABLES = {"vpd": "vpd_hourly", "heat_index": "heat_index_hourly"}


_NEEDS_REFERENCE = {
    *("spi", "sri", "spi_drought", "sri_drought"),
    *("tx90p", "tn10p", "tx10p", "tn90p", "wsdi", "csdi"),
    *("r95p", "r99p", "high_flow", "low_flow"),
}


class VariableConfig(BaseModel):
    """Source column or NetCDF variable and optional overrides."""

    model_config = ConfigDict(extra="forbid")

    name: str
    units: str | None = None
    path: Path | None = None


class InputConfig(BaseModel):
    """Input dataset configuration."""

    model_config = ConfigDict(extra="forbid")

    format: Literal["csv", "netcdf"]
    path: Path | None = None
    metadata: Path | None = None
    variables: dict[VariableName, VariableConfig] = Field(min_length=1)

    @property
    def has_station_columns(self) -> bool:
        """Whether the input is one CSV file with a column for each station."""
        return (
            self.format == "csv"
            and self.path is not None
            and self.path.suffix.lower() == ".csv"
        )

    @model_validator(mode="after")
    def _validate_format_fields(self) -> Self:
        if self.format == "csv":
            if self.path is None:
                raise ValueError("CSV input requires 'path'.")
            if self.has_station_columns and len(self.variables) != 1:
                raise ValueError("One CSV file for all stations holds one variable.")
            if self.metadata is None and not self.has_station_columns:
                raise ValueError("A folder of CSV files requires 'metadata'.")
            for key, variable in self.variables.items():
                if variable.path is not None:
                    raise ValueError(f"CSV variable {key!r} cannot specify 'path'.")
                if not variable.units or not variable.units.strip():
                    raise ValueError(f"CSV variable {key!r} requires 'units'.")
        elif self.metadata is not None:
            raise ValueError("'metadata' is only supported for CSV input.")
        elif self.path is None and any(v.path is None for v in self.variables.values()):
            raise ValueError("NetCDF requires 'path' on the input or every variable.")
        return self


class Rx5dayConfig(BaseModel):
    """Configuration for the Rx5day precipitation index."""

    model_config = ConfigDict(extra="forbid")

    id: Literal["rx5day"]


class SpiConfig(BaseModel):
    """Configuration for the standardized precipitation or runoff index."""

    model_config = ConfigDict(extra="forbid")

    id: Literal["spi", "sri"]
    scales: list[SpiScale] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_scales(self) -> Self:
        if len(set(self.scales)) != len(self.scales):
            raise ValueError("'scales' must not contain duplicates.")
        return self


class SimpleIndexConfig(BaseModel):
    """Indices without options."""

    model_config = ConfigDict(extra="forbid")

    id: (
        Literal["txx", "tnn", "dtr", "tx90p", "tn10p", "hurs_mean", "vpd"]
        | Literal["q_mean", "q_max", "q7min", "q95", "bfi"]
        | Literal["rx1day", "rx3day", "prcptot", "sdii", "cdd", "cwd", "r95p", "r99p"]
        | Literal["txn", "tnx", "tx10p", "tn90p", "wsdi", "csdi"]
        | Literal["q_min", "q30min", "q3max", "q7max", "q5", "q10", "q90", "flashiness"]
    )


class HotDaysConfig(BaseModel):
    """Threshold for counting hot days in degC."""

    model_config = ConfigDict(extra="forbid")

    id: Literal["hot_days"]
    threshold: FiniteFloat = 35.0


class HeatIndexConfig(BaseModel):
    """Heat index threshold in degC."""

    model_config = ConfigDict(extra="forbid")

    id: Literal["heat_index"]
    threshold: FiniteFloat = 41.0


class HotSpellConfig(BaseModel):
    """Threshold for the longest hot spell in degC."""

    model_config = ConfigDict(extra="forbid")

    id: Literal["hot_spell"]
    threshold: FiniteFloat = 35.0


class ColdDaysConfig(BaseModel):
    """Threshold for daily mean temperature on cold days in degC."""

    model_config = ConfigDict(extra="forbid")

    id: Literal["cold_days"]
    threshold: FiniteFloat = 15.0


class TropicalNightsConfig(BaseModel):
    """Threshold for warm nights in degC."""

    model_config = ConfigDict(extra="forbid")

    id: Literal["tropical_nights"]
    threshold: FiniteFloat = 20.0


ExceedancePercent = Annotated[FiniteFloat, Field(gt=0, lt=100)]


def _check_increasing(values: list[float]) -> list[float]:
    if values != sorted(set(values)):
        raise ValueError("values must increase without duplicates.")
    return values


class RainDaysConfig(BaseModel):
    """Daily rainfall thresholds in mm."""

    model_config = ConfigDict(extra="forbid")

    id: Literal["rain_days"]
    thresholds: Annotated[
        list[Annotated[FiniteFloat, Field(gt=0)]], AfterValidator(_check_increasing)
    ] = Field(default=[10, 20, 50, 100], min_length=1)


class DroughtConfig(BaseModel):
    """Accumulation scale in months for the yearly drought summary."""

    model_config = ConfigDict(extra="forbid")

    id: Literal["spi_drought", "sri_drought"]
    scale: SpiScale = 3


class FlowEventsConfig(BaseModel):
    """Percentage of reference days on which the threshold flow is exceeded."""

    model_config = ConfigDict(extra="forbid")

    id: Literal["high_flow", "low_flow"]
    exceedance: ExceedancePercent | None = None

    @model_validator(mode="after")
    def _set_default(self) -> Self:
        if self.exceedance is None:
            self.exceedance = 5.0 if self.id == "high_flow" else 95.0
        return self


class AepConfig(BaseModel):
    """Annual exceedance probabilities in percent and the years to fit."""

    model_config = ConfigDict(extra="forbid")

    id: (
        Literal["aep_rx1day", "aep_rx3day", "aep_rx5day", "aep_txx", "aep_tnn"]
        | Literal["aep_q_max", "aep_q3max", "aep_q7max", "aep_q7min", "aep_q30min"]
    )
    percent: Annotated[list[ExceedancePercent], AfterValidator(_check_increasing)] = (
        Field(default=[1, 2, 5, 10, 20, 50], min_length=1)
    )
    period: tuple[StrictInt, StrictInt] | None = None

    @model_validator(mode="after")
    def _validate_period(self) -> Self:
        if self.period is not None and self.period[1] - self.period[0] + 1 < 20:
            raise ValueError("'period' must span at least 20 years.")
        return self


class FlowDurationConfig(BaseModel):
    """Percentages of time for the flow duration curve."""

    model_config = ConfigDict(extra="forbid")

    id: Literal["flow_duration"]
    exceedance: Annotated[
        list[ExceedancePercent], AfterValidator(_check_increasing)
    ] = Field(default=[1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99], min_length=1)


IndexConfig = Annotated[
    Rx5dayConfig
    | SpiConfig
    | SimpleIndexConfig
    | HotDaysConfig
    | HeatIndexConfig
    | FlowDurationConfig
    | HotSpellConfig
    | ColdDaysConfig
    | TropicalNightsConfig
    | RainDaysConfig
    | DroughtConfig
    | FlowEventsConfig
    | AepConfig,
    Field(discriminator="id"),
]


class OutputConfig(BaseModel):
    """Output directory configuration."""

    model_config = ConfigDict(extra="forbid")

    path: Path


class RunConfig(BaseModel):
    """Top-level configuration for a climflow run."""

    model_config = ConfigDict(extra="forbid")

    input: InputConfig
    year_start_month: StrictInt = Field(default=1, ge=1, le=12)
    reference_period: tuple[StrictInt, StrictInt] | None = None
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

        for index_id in ids:
            for variable in INDEX_VARIABLES[index_id]:
                if variable not in self.input.variables:
                    raise ValueError(
                        f"Index {index_id!r} requires variable {variable!r}."
                    )
            if index_id in _NEEDS_REFERENCE and self.reference_period is None:
                raise ValueError(f"Index {index_id!r} requires 'reference_period'.")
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
            if not isinstance(key, Hashable):
                line = key_node.start_mark.line + 1
                raise ValueError(f"YAML key on line {line} must be a single value.")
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
    if config.input.path is not None:
        config.input.path = _resolve_path(config.input.path, base_dir)
    if config.input.metadata is not None:
        config.input.metadata = _resolve_path(config.input.metadata, base_dir)
    for variable in config.input.variables.values():
        if variable.path is not None:
            variable.path = _resolve_path(variable.path, base_dir)
    config.output.path = _resolve_path(config.output.path, base_dir)
    return config
