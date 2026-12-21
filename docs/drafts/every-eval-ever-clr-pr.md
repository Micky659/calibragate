# Draft pull request: Calibration Label Record (CLR) for Every Eval Ever

**Title:** Add CLR v0: a record format for human labels used to calibrate an AI grader

## Summary

Eval result formats record what a grader said. They rarely record **the human labels used to check the grader**,
and how those labels were drawn, which is what any bias correction (prediction-powered inference, Rogan–Gladen)
needs to be reproducible. This PR proposes CLR v0, one JSON object per label:

* what was labelled: `item_id`, `trace_digest`, `arm` (`hidden` when the annotator was blind to the version);
* the label: `human_label` = `pass` | `fail` | `indeterminate` | `{response_set: [...]}`, `rubric_version`;
* how it was drawn: `inclusion_prob` (π), `sampling_seed`, `drawn_by`, `anchor`;
* who and when: `annotator`, `is_change_author`, `labelled_at`, `time_spent_s`, `surface`;
* integrity: `prev_label_digest` (a hash chain, so deletions show), `digest`, optional `signature`.

Schema: `schemas/clr-v0.schema.json` (JSON Schema 2020-12, `additionalProperties: false`). Conformance fixtures
(valid, edited, reordered) with expected results: `conformance-kit/clr/`.

## Why it belongs here

With π and the seed recorded, anyone can recompute a calibrated pass rate from published grader outputs plus the
CLR file, and check that the labels were not cherry-picked. `is_change_author` lets readers discount labels from the
person whose change is being judged.

## Checklist

- [ ] Schema and fixtures added
- [ ] Mapping from the existing result format's item ids documented
- [ ] Example: 56 labels from the nordbahn case study (public, synthetic claims data)
