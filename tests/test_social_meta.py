"""Tests for social preview metadata on the published demo report."""

from __future__ import annotations

import json
import shutil
from html.parser import HTMLParser
from pathlib import Path

from calibragate.report import render_html
from scripts import add_social_meta

ROOT = Path(__file__).resolve().parents[1]


class _MetaParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.meta: dict[str, str] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "meta":
            return
        d = {k.lower(): (v or "") for k, v in attrs}
        key = d.get("property") or d.get("name")
        if key:
            self.meta[key] = d.get("content", "")


def _parse_meta(html_text: str) -> dict[str, str]:
    parser = _MetaParser()
    parser.feed(html_text)
    return parser.meta


def test_local_report_has_no_social_metadata(demo):
    _, result = demo
    local_html = render_html(result)
    meta = _parse_meta(local_html)
    assert not any(k.startswith(("og:", "twitter:")) for k in meta)
    assert "micky659.github.io" not in local_html
    assert "report.png" not in local_html


def test_published_page_has_social_metadata(demo, tmp_path):
    _, result = demo
    report = tmp_path / "report.html"
    index = tmp_path / "index.html"
    report.write_text(render_html(result), encoding="utf-8")
    shutil.copy2(report, index)
    shutil.copy2(ROOT / "docs" / "report.png", tmp_path / "report.png")

    assert add_social_meta.main([str(index)]) == 0

    updated = index.read_text(encoding="utf-8")
    meta = _parse_meta(updated)
    assert meta["og:type"] == "website"
    assert meta["og:url"] == add_social_meta.URL
    assert meta["og:title"] == add_social_meta.TITLE
    assert meta["og:description"] == add_social_meta.DESCRIPTION
    assert meta["og:image"] == add_social_meta.IMAGE
    assert meta["og:image"].startswith("https://")
    assert (tmp_path / meta["og:image"].rsplit("/", 1)[-1]).is_file()
    assert meta["twitter:card"] == "summary_large_image"
    assert meta["twitter:title"] == add_social_meta.TITLE
    assert meta["twitter:description"] == add_social_meta.DESCRIPTION
    assert meta["twitter:image"] == add_social_meta.IMAGE
    assert updated.index('property="og:image"') < updated.index("</head>")

    report_meta = _parse_meta(report.read_text(encoding="utf-8"))
    assert not any(k.startswith(("og:", "twitter:")) for k in report_meta)

    data = updated.split('<script id="data" type="application/json">', 1)[1].split("</script>", 1)[0]
    assert json.loads(data)["verdict"] == result["verdict"]
