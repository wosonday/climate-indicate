from importlib.metadata import version

import climflow


def test_package_is_installed():
    assert climflow.__doc__
    assert version("climflow") == "0.1.0"
