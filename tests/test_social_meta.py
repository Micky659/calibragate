"""Regression tests for social preview metadata on the published demo report."""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest
import yaml

from calibragate.report import render_html
from scripts import add_social_meta

ROOT = Path(__file__).resolve().parents[1]
PAGE_URL = "https://micky659.github.io/calibragate/"
IMAGE_URL = "https://micky659.github.io/calibragate/report.png"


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


def test_inject_social_meta_adds_open_graph_and_twitter_tags(demo):
    _, result = demo
    local_html = render_html(result)
    updated = add_social_meta.inject_social_meta(
        local_html,
        url=PAGE_URL,
        title="CalibraGate — Live Demo Report",
        description="Calibrated regression verdict for an AI agent change.",
        image_url=IMAGE_URL,
        image_file=ROOT / "docs" / "report.png",
        image_alt="CalibraGate demo report screenshot",
    )
    meta = _parse_meta(updated)
    assert meta["og:type"] == "website"
    assert meta["og:url"] == PAGE_URL
    assert meta["og:title"] == "CalibraGate — Live Demo Report"
    assert meta["og:description"] == "Calibrated regression verdict for an AI agent change."
    assert meta["og:image"] == IMAGE_URL
    assert meta["og:image:type"] == "image/png"
    assert meta["og:image:width"] == "1440"
    assert meta["og:image:height"] == "900"
    assert meta["og:image:alt"] == "CalibraGate demo report screenshot"
    assert meta["twitter:card"] == "summary_large_image"
    assert meta["twitter:title"] == "CalibraGate — Live Demo Report"
    assert meta["twitter:description"] == "Calibrated regression verdict for an AI agent change."
    assert meta["twitter:image"] == IMAGE_URL
    assert meta["twitter:image:alt"] == "CalibraGate demo report screenshot"

    # Existing report payload and structure are preserved.
    assert '<script id="data" type="application/json">' in updated
    data = updated.split('<script id="data" type="application/json">', 1)[1].split("</script>", 1)[0]
    assert json.loads(data)["verdict"] == result["verdict"]
    assert updated.index('property="og:image"') < updated.index("</head>")

    # Re-running is idempotent.
    twice = add_social_meta.inject_social_meta(
        updated,
        url=PAGE_URL,
        title="CalibraGate — Live Demo Report",
        description="Calibrated regression verdict for an AI agent change.",
        image_url=IMAGE_URL,
        image_file=ROOT / "docs" / "report.png",
        image_alt="CalibraGate demo report screenshot",
    )
    assert twice.count('property="og:image"') == 1
    assert twice.count('name="twitter:card"') == 1


def test_inject_social_meta_escapes_html_attributes():
    doc = '<html><head><title>A &amp; B</title></head><body>ok</body></html>'
    updated = add_social_meta.inject_social_meta(
        doc,
        url=PAGE_URL,
        title='Report <"v1"> & "v2"',
        description='Drop > 5% & <script>alert(1)</script>',
        image_url=IMAGE_URL,
        image_alt='Alt "quote" & <tag>',
    )
    assert "<script>alert(1)</script>" not in updated
    meta = _parse_meta(updated)
    assert meta["og:title"] == 'Report <"v1"> & "v2"'
    assert meta["og:description"] == "Drop > 5% & <script>alert(1)</script>"
    assert meta["og:image:alt"] == 'Alt "quote" & <tag>'


def test_inject_social_meta_handles_missing_image_and_description(tmp_path):
    doc = "<html><head><title>Minimal Report</title></head><body>ok</body></html>"
    missing_png = tmp_path / "does-not-exist.png"
    updated = add_social_meta.inject_social_meta(
        doc,
        url=PAGE_URL,
        image_url=IMAGE_URL,
        image_file=missing_png,
    )
    meta = _parse_meta(updated)
    assert meta["og:url"] == PAGE_URL
    assert meta["og:title"] == "Minimal Report"
    assert "og:description" not in meta
    assert "twitter:description" not in meta
    assert "og:image" not in meta
    assert "twitter:image" not in meta
    assert meta["twitter:card"] == "summary"


def test_inject_social_meta_falls_back_to_existing_description(demo):
    _, result = demo
    local_html = render_html(result)
    existing_desc = _parse_meta(local_html)["description"]
    updated = add_social_meta.inject_social_meta(local_html, url=PAGE_URL, image_url=None)
    meta = _parse_meta(updated)
    assert meta["og:description"] == existing_desc
    assert meta["twitter:description"] == existing_desc
    assert meta["twitter:card"] == "summary"
    assert "og:image" not in meta


def test_inject_social_meta_rejects_relative_urls_and_missing_head():
    doc = "<html><head><title>T</title></head><body></body></html>"
    with pytest.raises(ValueError, match="absolute http"):
        add_social_meta.inject_social_meta(doc, url="/relative/")
    with pytest.raises(ValueError, match="absolute http"):
        add_social_meta.inject_social_meta(doc, url=PAGE_URL, image_url="report.png")
    with pytest.raises(ValueError, match="</head>"):
        add_social_meta.inject_social_meta("<html><body>no head</body></html>", url=PAGE_URL)


def test_cli_updates_only_target_index_html(demo, tmp_path):
    _, result = demo
    local_html = render_html(result)
    report = tmp_path / "report.html"
    index = tmp_path / "index.html"
    report.write_text(local_html, encoding="utf-8")
    index.write_text(local_html, encoding="utf-8")

    code = add_social_meta.main(
        [
            str(index),
            "--url",
            PAGE_URL,
            "--title",
            "CalibraGate — Live Demo Report",
            "--image",
            IMAGE_URL,
            "--image-file",
            str(ROOT / "docs" / "report.png"),
        ]
    )
    assert code == 0
    assert _parse_meta(index.read_text(encoding="utf-8"))["og:image"] == IMAGE_URL
    report_meta = _parse_meta(report.read_text(encoding="utf-8"))
    assert not any(k.startswith(("og:", "twitter:")) for k in report_meta)


def test_pages_workflow_injects_social_metadata():
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    pages_steps = ci["jobs"]["pages"]["steps"]
    run_scripts = "\n".join(s.get("run", "") for s in pages_steps)
    assert "cp docs/report.png site/report.png" in run_scripts
    assert "python scripts/add_social_meta.py site/index.html" in run_scripts
    assert PAGE_URL in run_scripts
    assert IMAGE_URL in run_scripts
    assert not re.search(r"add_social_meta\.py\s+site/report\.html", run_scripts)
