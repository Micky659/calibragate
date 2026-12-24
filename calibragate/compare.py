"""`calibragate.compare(before, after)`: the gate's answer from Python, for a notebook or a script."""

from __future__ import annotations

import csv
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class Comparison:
    """`verdict` is the same word the command line prints; `change`, `low` and `high` are in points of pass rate."""

    result: dict[str, Any]

    @property
    def verdict(self) -> str:
        return str(self.result["verdict"])

    @property
    def change(self) -> float:
        return 100 * float(self.result["estimate"]["delta"]["estimate"])

    @property
    def low(self) -> float:
        return 100 * float(self.result["estimate"]["delta"]["lo"])

    @property
    def high(self) -> float:
        return 100 * float(self.result["estimate"]["delta"]["hi"])

    @property
    def got_worse(self) -> list[str]:
        """The cases that pass less often than before, biggest drop first."""
        from .report.terminal import worse_cases

        return [c[0] for c in worse_cases(self.result)]

    def show(self, details: bool = False) -> None:
        from rich.console import Console

        from .report.terminal import print_result

        print_result(Console(), self.result, details)

    def save_report(self, path: str | Path) -> Path:
        from .report import render_html

        Path(path).write_text(render_html(self.result), encoding="utf-8")
        return Path(path)

    def __repr__(self) -> str:
        return f"<{self.verdict}: {self.change:+.1f} points, likely {self.low:+.1f} to {self.high:+.1f}>"


def _as_file(data: Any, folder: Path, name: str) -> str:
    if isinstance(data, (str, Path)):
        return str(data)
    if hasattr(data, "to_dict") and hasattr(data, "columns"):  # a pandas (or pandas-like) DataFrame
        data = data.to_dict("records")
    if not isinstance(data, Iterable) or isinstance(data, Mapping):
        raise TypeError("compare() takes file paths, lists of rows (dicts) or DataFrames")
    rows = [dict(r) for r in data]
    path = folder / f"{name}.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    return str(path)


def compare(before: Any, after: Any = None, *, graded_by: str | None = None, tolerance: float | None = None,
            id_col: str | None = None, pass_col: str | None = None, pass_at: float | None = None, by: str | None = None,
            first: str | None = None, second: str | None = None) -> Comparison:
    """Did the pass rate get worse? `before` and `after` are result files, lists of rows or DataFrames; leave `after` out
    when one table holds both versions (`by` names the column, `first`/`second` the versions).

    `graded_by`: who decided pass or fail, "code", "human" or "ai". `tolerance`: the drop you accept, in points."""
    from .evaluate import Config, evaluate
    from .judge import Judge
    from .onboard import grade_imported, load_pair
    from .results import Options

    if graded_by not in (None, "code", "human", "ai"):
        raise ValueError(f"graded_by is code, human or ai, not {graded_by!r}")
    with tempfile.TemporaryDirectory(prefix="calibragate-") as tmp:
        pair = load_pair(_as_file(before, Path(tmp), "before"),
                         None if after is None else _as_file(after, Path(tmp), "after"),
                         Options(id_col, pass_col, pass_at, by, first, second))
    cfg = Config.load(None)
    if tolerance is not None:
        cfg.protocol.margin = tolerance / 100
    if pair.imported:
        cfg, _ = grade_imported(cfg, pair, graded_by)
    return Comparison(evaluate(pair.base, pair.cand, cfg, Judge(cfg.judge, cfg.judgments)))
