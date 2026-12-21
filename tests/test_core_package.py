"""calibragate-core ships stats/engine/looks unchanged: they must import nothing but the stdlib, numpy and each other."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "packages" / "calibragate-core"


def _shipped() -> list[str]:
    text = (CORE / "pyproject.toml").read_text(encoding="utf-8")
    return [m for m in re.findall(r'"\.\./\.\./calibragate/(\w+)\.py"', text) if m != "__init__"]  # core has its own


def test_core_modules_import_only_stdlib_numpy_and_each_other():
    shipped = set(_shipped())
    assert {"stats", "engine", "looks"} <= shipped
    allowed = set(sys.stdlib_module_names) | {"numpy", "__future__"}
    for name in shipped:
        tree = ast.parse((ROOT / "calibragate" / f"{name}.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] in allowed, f"{name}.py imports {a.name}"
            elif isinstance(node, ast.ImportFrom):
                if node.level:  # relative: must stay inside the core
                    assert (node.module or "").split(".")[0] in shipped, f"{name}.py imports .{node.module}"
                else:
                    assert (node.module or "").split(".")[0] in allowed, f"{name}.py imports {node.module}"


def test_core_version_tracks_the_main_package():
    text = (CORE / "pyproject.toml").read_text(encoding="utf-8")
    assert 'path = "../../calibragate/__init__.py"' in text and 'dependencies = ["numpy>=1.24"]' in text
