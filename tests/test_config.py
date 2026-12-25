import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from climate_indicate.config import SpiConfig, load_config


def _base_config() -> dict[str, Any]:
    return {
        "input": {
            "format": "csv",
            "path": "weather/",
            "metadata": "stations.csv",
            "variables": {"pr": {"name": "precip", "units": "mm d-1"}},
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
    base = tmp_path.resolve()
    assert cfg.input.format == "csv"
    assert cfg.input.path == base / "weather"
    assert cfg.input.metadata == base / "stations.csv"
    assert cfg.output.path == base / "results"
    assert cfg.reference_period == (1981, 2010)
    assert isinstance(cfg.indices[1], SpiConfig)
    assert cfg.indices[1].scales == [1, 3]


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="symlinks need extra rights on Windows",
)
def test_parent_folder_after_symlink_uses_real_location(tmp_path: Path) -> None:
    project_dir = tmp_path / "project"
    data_dir = tmp_path / "data"
    archive_dir = data_dir / "archive"
    real_weather = data_dir / "weather"
    project_dir.mkdir()
    archive_dir.mkdir(parents=True)
    real_weather.mkdir()
    (project_dir / "link").symlink_to(archive_dir, target_is_directory=True)

    data = _base_config()
    data["input"]["path"] = "link/../weather"
    cfg_path = project_dir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    cfg = load_config(cfg_path)
    assert cfg.input.path == real_weather.resolve()


def test_unknown_key_rejected(tmp_path: Path) -> None:
    data = _base_config()
    data["indicies"] = data["indices"]
    cfg_path = _write_config(tmp_path, data)
    with pytest.raises(ValidationError, match="extra_forbidden"):
        load_config(cfg_path)


def test_duplicate_yaml_key_rejected(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "input:",
                "  format: csv",
                "  path: weather/",
                "  metadata: stations.csv",
                "  variables: {pr: {name: precip, units: mm d-1}}",
                "year_start_month: 1",
                "reference_period: [1981, 2010]",
                "reference_period: [1991, 2020]",
                "indices:",
                "  - id: rx5day",
                "  - id: spi",
                "    scales: [1, 3]",
                "output:",
                "  path: results/",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="reference_period"):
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


@pytest.mark.parametrize("missing_key", ["path", "metadata", "variables"])
def test_csv_requires_input_fields(tmp_path: Path, missing_key: str) -> None:
    data = _base_config()
    del data["input"][missing_key]
    cfg_path = _write_config(tmp_path, data)
    with pytest.raises(ValidationError, match=missing_key):
        load_config(cfg_path)


@pytest.mark.parametrize("scale", [2, 24, True, 3.0])
def test_unsupported_scale_rejected(tmp_path: Path, scale: float) -> None:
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


def test_netcdf_without_units_and_metadata_loads(tmp_path: Path) -> None:
    data = _base_config()
    data["input"] = {
        "format": "netcdf",
        "path": "precip.nc",
        "variables": {"pr": {"name": "pr"}},
    }
    cfg = load_config(_write_config(tmp_path, data))
    assert cfg.input.format == "netcdf"
    assert cfg.input.path == tmp_path.resolve() / "precip.nc"
    assert cfg.input.metadata is None
    assert cfg.input.variables["pr"].units is None


def test_year_start_month_defaults_to_one(tmp_path: Path) -> None:
    data = _base_config()
    del data["year_start_month"]
    cfg = load_config(_write_config(tmp_path, data))
    assert cfg.year_start_month == 1


@pytest.mark.parametrize("month", [0, 13, True, 1.0])
def test_invalid_year_start_month_rejected(tmp_path: Path, month: float) -> None:
    data = _base_config()
    data["year_start_month"] = month
    cfg_path = _write_config(tmp_path, data)
    with pytest.raises(ValidationError):
        load_config(cfg_path)


def test_unknown_key_inside_input_rejected(tmp_path: Path) -> None:
    data = _base_config()
    data["input"]["unexpected"] = "value"
    cfg_path = _write_config(tmp_path, data)
    with pytest.raises(ValidationError, match="extra_forbidden"):
        load_config(cfg_path)


def test_spi_scales_six_and_twelve_load(tmp_path: Path) -> None:
    data = _base_config()
    data["indices"] = [{"id": "spi", "scales": [6, 12]}]
    cfg = load_config(_write_config(tmp_path, data))
    assert isinstance(cfg.indices[0], SpiConfig)
    assert cfg.indices[0].scales == [6, 12]


@pytest.mark.parametrize("year", [True, 1981.0])
def test_reference_years_are_strict_integers(tmp_path: Path, year: float) -> None:
    data = _base_config()
    data["reference_period"] = [year, 2010]
    with pytest.raises(ValidationError, match="reference_period"):
        load_config(_write_config(tmp_path, data))


@pytest.mark.parametrize(
    ("variables", "error"),
    [
        ({}, "variables"),
        ({"wind": {"name": "wind", "units": "m/s"}}, "wind"),
        ({"tas": {"units": "K"}}, "name"),
        ({"tas": {"name": "T", "units": "K", "extra": 1}}, "extra_forbidden"),
        ({"tas": {"name": "T", "units": "K", "path": "t.csv"}}, "path"),
        ({"tas": {"name": "T"}}, "units"),
        ({"tas": {"name": "T", "units": "  "}}, "units"),
    ],
)
def test_invalid_csv_variables(
    tmp_path: Path, variables: dict[str, Any], error: str
) -> None:
    data = _base_config()
    data["input"]["variables"] = variables
    with pytest.raises(ValidationError, match=error):
        load_config(_write_config(tmp_path, data))


def test_old_input_keys_rejected(tmp_path: Path) -> None:
    data = _base_config()
    data["input"].update(variable="rain", units="mm/day")
    with pytest.raises(ValidationError, match="extra_forbidden"):
        load_config(_write_config(tmp_path, data))


def test_netcdf_requires_a_path_for_each_variable(tmp_path: Path) -> None:
    data = _base_config()
    data["input"] = {
        "format": "netcdf",
        "variables": {"pr": {"name": "p", "path": "rain.nc"}, "tas": {"name": "T"}},
    }
    with pytest.raises(ValidationError, match="path"):
        load_config(_write_config(tmp_path, data))
    data["input"]["variables"]["tas"]["path"] = "temp.nc"
    cfg = load_config(_write_config(tmp_path, data))
    assert cfg.input.path is None
    assert cfg.input.variables["tas"].path == tmp_path.resolve() / "temp.nc"


@pytest.mark.parametrize(
    ("index", "missing"),
    [
        ("txx", "tasmax"),
        ("tnn", "tasmin"),
        ("hot_days", "tasmax"),
        ("dtr", "tasmax"),
        ("dtr", "tasmin"),
        ("tx90p", "tasmax"),
        ("tn10p", "tasmin"),
        ("hurs_mean", "hurs"),
        ("vpd", "tas"),
        ("vpd", "hurs"),
        ("heat_index", "tas"),
        ("heat_index", "hurs"),
        ("rx5day", "pr"),
        ("spi", "pr"),
    ],
)
def test_index_requires_declared_variables(
    tmp_path: Path, index: str, missing: str
) -> None:
    data = _base_config()
    data["input"] = {
        "format": "netcdf",
        "path": "weather.nc",
        "variables": {
            name: {"name": name}
            for name in ("pr", "tasmin", "tasmax", "tas", "hurs")
            if name != missing
        },
    }
    data["indices"] = [
        {"id": index, "scales": [1]} if index == "spi" else {"id": index}
    ]
    with pytest.raises(ValidationError, match=rf"{index}.*{missing}"):
        load_config(_write_config(tmp_path, data))


@pytest.mark.parametrize(("index", "key"), [("tx90p", "tasmax"), ("tn10p", "tasmin")])
def test_percentiles_need_reference(tmp_path: Path, index: str, key: str) -> None:
    data = _base_config()
    data["input"]["variables"][key] = {"name": "T", "units": "K"}
    data["indices"] = [{"id": index}]
    del data["reference_period"]
    with pytest.raises(ValidationError, match=rf"{index}.*reference_period"):
        load_config(_write_config(tmp_path, data))


@pytest.mark.parametrize(
    ("index", "default"), [("hot_days", 35.0), ("heat_index", 41.0)]
)
def test_index_thresholds(tmp_path: Path, index: str, default: float) -> None:
    data = _base_config()
    data["input"]["variables"] = {
        "tasmax": {"name": "TX", "units": "K"},
        "tas": {"name": "T", "units": "K"},
        "hurs": {"name": "RH", "units": "%"},
    }
    data["indices"] = [{"id": index}]
    cfg = load_config(_write_config(tmp_path, data))
    assert cfg.indices[0].model_dump()["threshold"] == default
    for value in (float("inf"), float("-inf"), float("nan"), True):
        data["indices"] = [{"id": index, "threshold": value}]
        with pytest.raises(ValidationError, match="threshold"):
            load_config(_write_config(tmp_path, data))


@pytest.mark.parametrize(
    "index", ["txx", "tnn", "dtr", "tx90p", "tn10p", "hurs_mean", "vpd"]
)
def test_plain_indices_forbid_options(tmp_path: Path, index: str) -> None:
    data = _base_config()
    data["indices"] = [{"id": index, "threshold": 30}]
    with pytest.raises(ValidationError, match="extra_forbidden"):
        load_config(_write_config(tmp_path, data))


def _streamflow_config() -> dict[str, Any]:
    data = _base_config()
    data["input"]["variables"] = {"q": {"name": "discharge", "units": "m3 s-1"}}
    data["indices"] = [{"id": "q7min"}, {"id": "sri", "scales": [3]}]
    return data


def test_streamflow_config_is_accepted(tmp_path: Path) -> None:
    cfg = load_config(_write_config(tmp_path, _streamflow_config()))
    assert [index.id for index in cfg.indices] == ["q7min", "sri"]


def test_sri_requires_reference_period(tmp_path: Path) -> None:
    data = _streamflow_config()
    del data["reference_period"]
    with pytest.raises(ValidationError, match="reference_period"):
        load_config(_write_config(tmp_path, data))


@pytest.mark.parametrize("exceedance", [[], [0], [100], [5, 5], [95, 5]])
def test_wrong_exceedance_is_rejected(tmp_path: Path, exceedance: list[float]) -> None:
    data = _streamflow_config()
    data["indices"] = [{"id": "flow_duration", "exceedance": exceedance}]
    with pytest.raises(ValidationError, match="exceedance"):
        load_config(_write_config(tmp_path, data))


def test_one_csv_for_all_stations(tmp_path: Path) -> None:
    data = _streamflow_config()
    data["input"]["path"] = "flow.csv"
    del data["input"]["metadata"]
    assert load_config(_write_config(tmp_path, data)).input.has_station_columns
    data["input"]["variables"]["pr"] = {"name": "rain", "units": "mm d-1"}
    with pytest.raises(ValidationError, match="one variable"):
        load_config(_write_config(tmp_path, data))


@pytest.mark.parametrize(
    ("index", "message"),
    [
        ({"id": "aep_q_max", "percent": [10, 5]}, "percent"),
        ({"id": "aep_q_max", "percent": [0]}, "percent"),
        ({"id": "aep_q_max", "percent": []}, "percent"),
        ({"id": "aep_q_max", "period": [2001, 2019]}, "20 years"),
        ({"id": "low_flow", "exceedance": 100}, "exceedance"),
        ({"id": "sri_drought", "scale": 2}, "scale"),
        ({"id": "rain_days", "thresholds": [0, 10]}, "thresholds"),
        ({"id": "rain_days", "thresholds": [10, 10]}, "increase"),
        ({"id": "rain_days", "thresholds": [True, 10]}, "thresholds"),
        ({"id": "aep_q_max", "percent": [True]}, "percent"),
        ({"id": "low_flow", "exceedance": True}, "exceedance"),
    ],
)
def test_wrong_options_of_extremes(
    tmp_path: Path, index: dict[str, Any], message: str
) -> None:
    data = _streamflow_config()
    data["indices"] = [index]
    with pytest.raises(ValidationError, match=message):
        load_config(_write_config(tmp_path, data))


def test_defaults_of_extremes(tmp_path: Path) -> None:
    data = _streamflow_config()
    data["indices"] = [
        {"id": "high_flow"},
        {"id": "low_flow"},
        {"id": "sri_drought"},
        {"id": "aep_q_max", "period": [2001, 2020]},
    ]
    indices = [
        i.model_dump() for i in load_config(_write_config(tmp_path, data)).indices
    ]
    assert [i["exceedance"] for i in indices[:2]] == [5, 95]
    assert indices[2]["scale"] == 3
    assert indices[3]["percent"] == [1, 2, 5, 10, 20, 50]


@pytest.mark.parametrize(
    "index",
    ["spi_drought", "sri_drought", "tx10p", "tn90p", "wsdi", "csdi", "r95p", "r99p"]
    + ["high_flow", "low_flow"],
)
def test_extremes_need_a_reference(tmp_path: Path, index: str) -> None:
    data = _base_config()
    data["input"] = {
        "format": "netcdf",
        "path": "a.nc",
        "variables": {n: {"name": n} for n in ("pr", "tasmax", "tasmin", "q")},
    }
    data["indices"] = [{"id": index}]
    del data["reference_period"]
    with pytest.raises(ValidationError, match=rf"{index}.*reference_period"):
        load_config(_write_config(tmp_path, data))


def test_key_that_is_a_list_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("? [input]\n: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="key on line 1 must be a single value"):
        load_config(path)
