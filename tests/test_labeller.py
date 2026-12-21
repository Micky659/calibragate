"""The browser labeller: blind payload, labels appended as given, cross-origin posts refused."""

from __future__ import annotations

import json
import urllib.request

import pytest

from calibragate.labeller import serve
from calibragate.labels import load_labels
from tests import synth


def _queue():
    run = synth.run("cand", {"c1": [True], "c2": [False]})
    return [{"trace": t, "run_id": run.run_id, "pi": 0.5} for t in run.traces]


def _post(url, body, origin=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **({"Origin": origin} if origin else {})})
    return urllib.request.urlopen(req, timeout=5)


def test_labeller_is_blind_and_appends_labels(tmp_path):
    labels = tmp_path / "labels.jsonl"
    httpd, session = serve(_queue(), labels, by="tester", port=0, open_browser=False, block=False)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/", timeout=5).read().decode()
        assert "blind grading" in page and 'data-c="p"' in page
        items = json.loads(urllib.request.urlopen(base + "/api/items", timeout=5).read())["items"]
        assert len(items) == 2
        assert all(set(it) == {"i", "case", "input", "expected", "steps", "output"} for it in items)  # no version
        assert json.loads(_post(base + "/api/label", {"i": 0, "choice": "p", "note": "ok"}).read())["done"] == 1
        _post(base + "/api/label", {"i": 1, "choice": "?"})
        with pytest.raises(urllib.error.HTTPError):
            _post(base + "/api/label", {"i": 0, "choice": "f"}, origin="https://evil.example")
        with pytest.raises(urllib.error.HTTPError):
            _post(base + "/api/label", {"i": 9, "choice": "p"})
    finally:
        httpd.shutdown()
    labs = load_labels(labels)
    assert [(lab.human, lab.status, lab.by) for lab in labs] == [(1, "labelled", "tester"), (None, "unsure", "tester")]
    assert labs[0].note == "ok"
