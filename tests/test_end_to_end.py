import json
import re

from calibragate.cli import main
from calibragate.report import render_html, render_markdown
from calibragate.report.markdown import MARKER


def test_demo_catches_the_regression_and_blames_the_retriever(demo):
    _, r = demo
    assert r["verdict"] == "REGRESSION" and r["exit_code"] == 1
    assert r["method"] == "ppi"
    truth = r["ground_truth"]["delta"]
    ppi = r["estimates"]["ppi_delta"]
    assert ppi["lo"] <= truth <= ppi["hi"]
    raw = r["estimates"]["raw_delta"]
    assert raw["estimate"] > truth  # the uncorrected judge understates the drop
    assert r["blame"]["method"] == "counterfactual"
    assert r["blame"]["agents"][0]["agent"] == "retriever"
    assert r["contract"]["new_error_cases"] > 0


def test_judge_health_checks_pass_on_the_demo(demo):
    _, r = demo
    status = {c["id"]: c["status"] for c in r["judge"]["checks"]}
    assert status.get("JUDGE_AGREEMENT") == "pass"


def test_report_is_self_contained(demo):
    _, r = demo
    html = render_html(r)
    assert "__DATA__" not in html and "__TITLE__" not in html
    assert not re.search(r"<(script|link)[^>]+(src|href)=[\"']https?://", html)  # no network
    data = html.split('<script id="data" type="application/json">', 1)[1].split("</script>", 1)[0]
    assert json.loads(data)["verdict"] == "REGRESSION"


def test_markdown_comment(demo):
    _, r = demo
    md = render_markdown(r, "https://example.invalid/report")
    assert md.startswith(MARKER) and "REGRESSION" in md and "example.invalid" in md


def test_cli_eval_exit_codes(demo, tmp_path):
    out, _ = demo
    args = [str(out / "baseline.jsonl"), str(out / "candidate.jsonl"), "--config", str(out / "calibragate.yaml"),
            "--json", str(tmp_path / "r.json"), "--md", str(tmp_path / "s.md")]
    assert main(["eval", *args]) == 1
    assert main(["eval", *args, "--no-fail"]) == 0
    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["verdict"] == "REGRESSION"
    # main vs main: nothing changed, so the gate passes
    same = [str(out / "baseline.jsonl"), str(out / "baseline.jsonl"), "--config", str(out / "calibragate.yaml"),
            "--no-probes", "--contract", str(out / "contract.yaml")]
    assert main(["eval", *same, "--method", "raw", "--floor", "0"]) == 0


def test_cli_replay_detects_stale_code(demo):
    out, _ = demo
    cassette, cases = str(out / "candidate.jsonl"), str(out / "cases.jsonl")
    assert main(["replay", "calibragate.demo.agent:support_v2", cassette, "--cases", cases]) == 0
    assert main(["replay", "calibragate.demo.agent:support_v1", cassette, "--cases", cases]) == 4


def test_cli_power():
    assert main(["power", "--base", "0.9", "--drop", "0.1"]) == 0


def test_offline_gate_uses_only_the_committed_judgment_cache(demo, tmp_path):
    out, _ = demo
    cfg = (out / "calibragate.yaml").read_text(encoding="utf-8")
    import re

    for key in ("contract", "calibration", "labels"):
        cfg = re.sub(rf"(?m)^{key}: ", f"{key}: {out.as_posix()}/", cfg)
    cfg = cfg.replace("judgments: .calibragate/judgments.jsonl", "judgments: cache/judgments.jsonl")
    (tmp_path / "calibragate.yaml").write_text(cfg, encoding="utf-8")
    runs = [str(out / "baseline.jsonl"), str(out / "candidate.jsonl")]
    conf = ["--config", str(tmp_path / "calibragate.yaml")]
    assert main(["eval", *runs, *conf, "--offline"]) == 2  # empty cache: a clean error, not a model call
    assert main(["judge", *runs, *conf]) == 0
    assert (tmp_path / "cache" / "judgments.jsonl").exists()
    assert main(["eval", *runs, *conf, "--offline", "--json", str(tmp_path / "r.json")]) == 1
    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["verdict"] == "REGRESSION"


def test_blame_file_is_used_only_for_the_runs_it_was_computed_for(demo, tmp_path):
    out, _ = demo
    runs = [str(out / "baseline.jsonl"), str(out / "candidate.jsonl")]
    conf = ["--config", str(out / "calibragate.yaml")]
    assert main(["blame", *runs, *conf, "--agent", "calibragate.demo.agent:support_v2",
                 "--json", str(tmp_path / "blame.json")]) == 0
    assert main(["eval", *runs, *conf, "--blame-file", str(tmp_path / "blame.json"), "--no-probes",
                 "--json", str(tmp_path / "r.json"), "--no-fail"]) == 0
    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["blame"]["method"] == "counterfactual"
    swapped = [runs[1], runs[0]]  # different runs: the stale blame file must be ignored
    assert main(["eval", *swapped, *conf, "--blame-file", str(tmp_path / "blame.json"), "--no-probes",
                 "--json", str(tmp_path / "r2.json"), "--no-fail"]) == 0
    assert json.loads((tmp_path / "r2.json").read_text(encoding="utf-8")).get("blame") is None
