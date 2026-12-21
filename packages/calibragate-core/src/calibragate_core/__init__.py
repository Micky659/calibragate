"""calibragate-core: the statistics engine of CalibraGate, without the CLI, recorders or report.

    from calibragate_core.stats import ArmData                 # one arm's grader verdicts and drawn human labels
    from calibragate_core.engine import estimate, decide       # calibrated (PPI) estimate, non-inferiority decision
    from calibragate_core.looks import evidence_key, look_for  # count looks by distinct evidence
    from calibragate_core.sequential import boundaries          # group-sequential (decide-until) boundaries

The modules are the same files as in `calibragate` (copied at build time), so results are identical.
"""
