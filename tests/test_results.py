"""Results people already have: format and column detection, one file or two, who decided pass or fail, `compare()`.
The Promptfoo, DeepEval and JUnit files in tests/fixtures/results are real exports."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import calibragate
from calibragate import results
from calibragate.cli import main

FX = Path(__file__).parent / "fixtures" / "results"


@pytest.fixture(autouse=True)
def elsewhere(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def table(name: str, text: str) -> Path:
    Path(name).write_text(text, encoding="utf-8", newline="")
    return Path(name)


def rows(run) -> list[tuple[str, int, bool]]:
    return [(t.case_id, t.repeat, bool(t.root.attributes["calibragate.import.score"])) for t in run.traces]


@pytest.mark.parametrize("text", [
    "id,passed\na,1\na,0\nb,1\n", "ID;Passed\na;yes\na;no\nb;yes\n", "test_id\tresult\na\tPASS\na\tFAIL\nb\tPASS\n",
    '[{"id":"a","passed":true},{"id":"a","passed":false},{"id":"b","passed":true}]',
    '{"id":"a","passed":true}\n{"id":"a","passed":false}\n{"id":"b","passed":true}\n',
    '{"results":[{"case_id":"a","score":1.0},{"case_id":"a","score":0.2},{"case_id":"b","score":0.5}]}',
    "\ufeffid,score\na,100%\na,10%\nb,50%\n", "id,score\na,\"0,9\"\na,\"0,1\"\nb,1\n",
])
def test_columns_and_repeats_are_detected(text: str):
    p = table("t.txt", text)
    assert results.is_results(p) and rows(results.load(p)) == [("a", 0, True), ("a", 1, False), ("b", 0, True)]


@pytest.mark.parametrize("text,says", [
    ("id,score\na,4\nb,5\n", "--pass-at"), ("id,note\na,x\n", "--pass-col"), ("id,passed\na,1\nb,\n", "line 3"),
    ("id,passed\na,maybe\n", "maybe"), ("id,passed\n", "no rows"), ("", "empty"), ("id,passed\n,1\n", "case id"),
    ("id,passed\na,1,2\n", "3 values"), ('{"id":"a","passed":1}\n{oops\n', "line 2"),
])
def test_unclear_files_are_refused_with_the_way_out(text: str, says: str):
    with pytest.raises(results.ResultsError, match=says):
        results.load(table("t.csv" if "{" not in text else "t.jsonl", text))


def test_scale_and_named_columns():
    p = table("t.csv", "q,stars\na,4\nb,3\n")
    run = results.load(p, opts=results.Options(id_col="Q", pass_col="stars", pass_at=4))
    assert rows(run) == [("a", 0, True), ("b", 0, False)]


def test_recordings_are_not_mistaken_for_tables():
    from calibragate.model import RunSet

    RunSet(label="x").save("empty.jsonl")
    table("otlp.json", '{"resourceSpans": []}')
    table("ref", "store://abc\n")
    assert not any(results.is_results(p) for p in ("empty.jsonl", "otlp.json", "ref"))


def test_one_file_with_both_versions():
    wide = table("w.csv", "case,before,after\na,pass,fail\nb,pass,pass\n")
    b, c = results.load_both(wide)
    assert rows(b) == [("a", 0, True), ("b", 0, True)] and rows(c) == [("a", 0, False), ("b", 0, True)]
    long = table("l.csv", "id,model,passed\na,x,1\nb,x,1\na,y,0\nb,y,1\n")
    with pytest.raises(results.ResultsError, match="which version came first"):
        results.load_both(long)
    b, c = results.load_both(long, results.Options(before="y"))
    assert (b.label, c.label) == ("y", "x")


def test_ids_that_change_per_run_fall_back_to_the_input():
    b = results.load(table("b.csv", "id,input,passed\n1,hi,1\n2,yo,1\n"))
    c = results.load(table("c.csv", "id,input,passed\n8,yo,0\n9,hi,1\n"))
    assert results.pair_up(b, c) and b.case_ids == ["hi", "yo"] and set(c.case_ids) == {"hi", "yo"}


def test_real_exports():
    b, c = results.load_both(FX / "promptfoo.json", results.Options(before="1:"))
    assert [x[2] for x in rows(b)] == [True] * 4 and sum(x[2] for x in rows(c)) == 2 and len(b.case_ids) == 2
    b2, c2 = results.load_both(FX / "promptfoo.csv", results.Options(before="1:"))
    assert [x[1:] for x in rows(b2)] == [x[1:] for x in rows(b)] and sum(x[2] for x in rows(c2)) == 2
    assert rows(results.load(FX / "deepeval.json")) == [("2+2", 0, True), ("sum", 0, False)]
    assert sum(x[2] for x in rows(results.load(FX / "junit-after.xml"))) == 5  # the skipped test is left out


def test_xml_entities_are_refused():
    with pytest.raises(results.ResultsError, match="entities"):
        results.load(table("x.xml", '<!DOCTYPE a [<!ENTITY b "c">]><testsuite/>'))


def _two(drop: bool = True) -> tuple[str, str]:
    head = "id,passed,output\n"
    table("before.csv", head + "".join(f"c{i},1,ok {i} {k}\n" for i in range(20) for k in range(3)))
    table("after.csv", head + "".join(f"c{i},{int(not drop or i % 2)},new {i} {k}\n" for i in range(20) for k in range(3)))
    return "before.csv", "after.csv"


def test_check_two_tables_and_who_graded_them(capsys):
    assert main(["check", *_two(), "--graded-by", "code", "--json", "r.json"]) == 1
    r = json.loads(Path("r.json").read_text(encoding="utf-8"))
    assert r["exact"] and r["calibrated"] and r["verdict"] == "REGRESSION"
    assert "Got worse" in capsys.readouterr().err
    same = _two(drop=False)
    assert main(["check", *same]) == 10  # nobody said who graded: an unchecked AI is assumed
    assert "--graded-by" in capsys.readouterr().err
    assert main(["check", *same, "--graded-by", "human"]) == 0
    assert main(["check", "before.csv"]) == 64 and main(["check", "nope.csv", "after.csv"]) == 66


def test_a_table_cannot_replace_the_configured_grader_or_a_recording(capsys):
    Path("evals").mkdir()
    table("evals/gate.toml", '[grader]\ntype = "llm"\nmodel = "m"\n')
    table("b.csv", "id,passed\na,1\nb,1\n")
    assert main(["check", "b.csv", "b.csv"]) == 65 and "names a grader" in " ".join(capsys.readouterr().err.split())
    from calibragate.model import RunSet

    RunSet(label="x").save("run.jsonl")
    assert main(["check", "run.jsonl", "b.csv"]) == 65


def test_an_unstarted_draw_does_not_change_the_result(capsys):
    before, after = _two(drop=False)
    assert main(["label", before, after, "--csv", "todo.csv", "--by", "me", "--budget", "40"]) == 0
    assert main(["label", "--import", "todo.csv"]) == 65
    assert main(["check", before, after]) == 10
    import csv

    with open("todo.csv", encoding="utf-8-sig", newline="") as f:
        todo = list(csv.DictReader(f))
    col = next(c for c in todo[0] if c.startswith("human"))
    with open("todo.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(todo[0]))
        w.writeheader()
        w.writerows({**t, col: "1"} for t in todo)
    assert main(["label", "--import", "todo.csv"]) == 0
    main(["check", before, after, "--json", "r.json"])
    assert json.loads(Path("r.json").read_text(encoding="utf-8"))["method"] == "ppi"


def test_cases_in_one_file_only_are_reported(capsys):
    b = table("b.csv", "id,passed\n" + "".join(f"c{i},1\n" for i in range(9)))
    c = table("c.csv", "id,passed\n" + "".join(f"c{i},1\n" for i in range(7)))
    main(["check", str(b), str(c), "--graded-by", "code"])
    assert "2 case(s) only in before" in " ".join(capsys.readouterr().err.split())
    table("d.csv", "id,passed\nx,1\ny,1\n")
    assert main(["check", str(b), "d.csv", "--graded-by", "code"]) == 65
    assert "'c0'" in capsys.readouterr().err


def test_compare_from_python():
    before = [{"id": i, "passed": True} for i in range(20) for _ in range(3)]
    after = [{"id": i, "passed": i > 9} for i in range(20) for _ in range(3)]
    r = calibragate.compare(before, after, graded_by="code")
    assert r.verdict == "REGRESSION" and r.high < 0 and len(r.got_worse) == 10 and "REGRESSION" in repr(r)

    class Frame:  # what compare() needs of a DataFrame
        columns = ["id", "passed"]

        def to_dict(self, how: str) -> list[dict[str, object]]:
            assert how == "records"
            return before

    assert calibragate.compare(Frame(), before, graded_by="code").verdict == "PASS"
    assert r.save_report("r.html").stat().st_size > 1000


def test_add_reads_a_table_of_questions():
    import yaml

    table("q.csv", "question,ideal\nhi?,hello\nbye?,\n")
    assert main(["add", "q.csv", "--cases", "cases.yaml"]) == 0
    got = yaml.safe_load(Path("cases.yaml").read_text(encoding="utf-8"))["cases"]
    assert [c["input"] for c in got] == ["hi?", "bye?"] and got[1]["expected"] == "TODO"
