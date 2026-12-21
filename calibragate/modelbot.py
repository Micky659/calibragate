"""Modelbot: read a community feed of model deprecations and prices, and propose a certified switch.

The feed (`models.yaml`) lists models with their retirement dates, replacements and prices. When the agent's model is
retiring soon, or a listed replacement is cheaper, the scheduled workflow (`examples/workflows/modelbot.yml`)
runs `cg check --model NEW` (both arms live, population estimand) and opens a pull request with the certificate
attached. The bot never merges: the certificate says whether the switch is safe for the case population, and a
person decides.

Feed format:

    models:
      - id: provider/model-a
        retire_on: 2027-03-01        # optional
        replacement: provider/model-b # optional
        price_in: 1.00               # USD per 1M input tokens, optional
        price_out: 5.00
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any


def load_feed(path: str | Path) -> dict[str, dict[str, Any]]:
    import yaml

    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    models = doc.get("models") if isinstance(doc, dict) else None
    if not isinstance(models, list):
        raise ValueError(f"{path}: expected a top-level `models:` list")
    out: dict[str, dict[str, Any]] = {}
    for i, m in enumerate(models):
        if not isinstance(m, dict) or not m.get("id"):
            raise ValueError(f"{path}: models[{i}] needs an `id`")
        out[str(m["id"])] = m
    return out


def _date(v: Any) -> dt.date | None:
    if v is None:
        return None
    if isinstance(v, dt.date):
        return v
    return dt.date.fromisoformat(str(v))


def plan(feed: dict[str, dict[str, Any]], current: str, today: dt.date | None = None, warn_days: int = 60,
         min_saving: float = 0.2) -> dict[str, Any]:
    """Whether to propose a switch, to what, and why."""
    today = today or dt.date.today()
    cur = feed.get(current)
    if cur is None:
        return {"propose": False, "current": current, "why": f"{current} is not in the feed"}
    retire = _date(cur.get("retire_on"))
    reasons: list[str] = []
    target = cur.get("replacement")
    if retire and (retire - today).days <= warn_days:
        left = (retire - today).days
        reasons.append(f"{current} retires on {retire.isoformat()} ({'in ' + str(left) + ' days' if left >= 0 else 'already'})")
    if target and target in feed:
        def cost(m: dict[str, Any]) -> float | None:
            if m.get("price_in") is None or m.get("price_out") is None:
                return None
            return float(m["price_in"]) + 4 * float(m["price_out"])  # a typical 1:4 in:out token-cost blend

        a, b = cost(cur), cost(feed[target])
        if a and b is not None and b <= (1 - min_saving) * a:
            reasons.append(f"{target} costs about {100 * (1 - b / a):.0f}% less per token")
    if not reasons or not target:
        return {"propose": False, "current": current, "target": target,
                "why": "; ".join(reasons) or "no retirement soon and no cheaper listed replacement"}
    return {"propose": True, "current": current, "target": target, "why": "; ".join(reasons),
            "branch": f"modelbot/{str(target).replace('/', '-')}"}


def pr_body(p: dict[str, Any], certificate_md: str | None) -> str:
    lines = [f"## Model switch proposal: `{p['current']}` → `{p['target']}`", "", f"Why: {p['why']}.", "",
             "Both arms were run live on the case population (`cg check --model`); the certificate below says "
             "whether the switch is safe at the gate's tolerance. Modelbot never merges.", ""]
    lines += [certificate_md] if certificate_md else ["_No certificate: the check did not run (see the job log)._"]
    return "\n".join(lines)
