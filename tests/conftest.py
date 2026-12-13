import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
pytest_plugins = ["pytester"]


@pytest.fixture(scope="session")
def demo(tmp_path_factory):
    """The full offline demo, built once per test session."""
    from calibragate.demo.run import build_demo

    out = tmp_path_factory.mktemp("demo")
    result = build_demo(out, log=lambda m: None)
    return out, result
