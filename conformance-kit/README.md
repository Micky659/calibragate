# Conformance kit for GVR v0, the ledger and CLR v0

Fixtures and the verdict a reader must give for each (`expected.json`). CalibraGate's own readers:

```bash
cg verify conformance-kit/gvr/valid.json            # exit 0
cg verify conformance-kit/gvr/tampered-outcome.json # exit 65
cg verify conformance-kit/gvr/ledger-pruned         # exit 65
cg clr validate conformance-kit/clr/edited-label.jsonl  # exit 65
```

A digest is sha256 over the RFC 8785 (JCS) form of the record without `integrity.digest` and `integrity.signatures`. Regenerate with `python scripts/make_conformance_kit.py`.
