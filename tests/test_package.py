from importlib.metadata import version

import climate_indicate


def test_package_is_installed():
    assert climate_indicate.__doc__
    assert version("climate-indicate") == "0.1.0"
