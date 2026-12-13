"""Single-file HTML report: data embedded as JSON, rendered by inline vanilla JS. No network, no dependencies."""

from __future__ import annotations

import html
import json
import math
from importlib import resources
from typing import Any


def clean(value: Any) -> Any:
    """JSON has no NaN/Infinity: map them to null, recursively."""
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def render_html(result: dict[str, Any]) -> str:
    template = resources.files("calibragate.report").joinpath("template.html").read_text(encoding="utf-8")
    data = json.dumps(clean(result), ensure_ascii=False, default=str, allow_nan=False)
    # keep the JSON inert inside <script>: no closing tags, no HTML comments, no JS line separators
    data = data.replace("</", "<\\/").replace("<!--", "<\\!--").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    title = html.escape(f"CalibraGate · {result.get('verdict', '')} · {result.get('title') or result['cand']['label']}")
    head, tail = template.split("__DATA__", 1)
    return head.replace("__TITLE__", title) + data + tail
