# Contributing

Thanks for helping. CalibraGate decides whether code merges, so correctness beats features.

## Set up

```bash
git clone https://github.com/Micky659/calibragate && cd calibragate
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Before you open a pull request

```bash
ruff check .
mypy
pytest -q
python scripts/sync_docs.py --check     # README numbers, the sample PR comment and the shipped schemas are current
```

If you touch `stats.py`, `engine.py`, `sequential.py`, `evaluate.py` or a default in `protocol.py`, also run
`cg x conformance --quick` and say in the PR what changed in the table. A statistical change without a simulation
that shows its error rates does not merge.

## Conventions

* Plain language in everything a developer reads (PR comments, errors, CLI help). Every PR-comment template follows
  the four rules in `calibragate/report/markdown.py`: the decision in words; "N out of 100" with the worst case;
  the cause at `file:line` with one next step; and the scope and calibration status, which cannot be removed.
* Errors exit with a sysexits code (64 usage, 65 bad data, 66 missing file, 69 unavailable, 70 internal, 78 config)
  and never print a traceback unless `CALIBRAGATE_DEBUG=1`.
* No new runtime dependency without a reason in the PR. The statistics core (`packages/calibragate-core`) depends on
  numpy only.
* Tests do not call paid APIs. Mock the transport (see `tests/test_adapters.py`) or use the offline demo.
* Do not commit secrets, real user data or recordings that contain either; `cg redact` exists for that.

## Formats

Changes to the GVR or CLR schemas follow `GOVERNANCE.md`: add fields, never remove or re-type them within a
version, and update `schemas/` (the package copy is synced by `scripts/sync_docs.py`).
