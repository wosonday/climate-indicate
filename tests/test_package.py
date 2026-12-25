import re
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path

import climate_indicate


def test_package_is_installed():
    assert climate_indicate.__doc__
    assert version("climate-indicate") == "0.1.0"


def test_imported_packages_are_declared() -> None:
    root = Path(__file__).parents[1]
    imports = re.compile(r"^(?:from|import) (\w+)", re.MULTILINE)
    imported = {
        name
        for path in (root / "src").rglob("*.py")
        for name in imports.findall(path.read_text(encoding="utf-8"))
    }
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    declared = {
        re.split(r"[^\w-]", text)[0].replace("-", "_")
        for text in project["project"]["dependencies"]
    }
    known = {*declared, *sys.stdlib_module_names, "climate_indicate", "yaml"}
    assert "pyyaml" in declared
    assert imported - known == set()
