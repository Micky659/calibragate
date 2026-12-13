def test_agent_eval_marker(pytester, tmp_path):
    import toy_agent as T

    from calibragate.runner import record

    cassette = tmp_path / "toy.jsonl"
    record(T.agent, T.CASES, "base").save(cassette)
    pytester.syspathinsert(str(__import__("pathlib").Path(T.__file__).parent))
    pytester.makepyfile(f'''
import pytest

@pytest.mark.agent_eval(agent="toy_agent:agent", cassette=r"{cassette}")
def test_replays(agent_run):
    assert agent_run.fresh
    assert len(agent_run.traces) == 3

@pytest.mark.agent_eval(agent="toy_agent:agent", cassette=r"{cassette}")
def test_stale(agent_run):
    pass
''')
    pytester.makeconftest('''
import toy_agent
def pytest_runtest_setup(item):
    toy_agent.PROMPT = "changed" if item.name == "test_stale" else "Answer briefly."
''')
    res = pytester.runpytest()
    res.assert_outcomes(passed=1, errors=1)
    res.stdout.fnmatch_lines(["*stale cassette*"])
