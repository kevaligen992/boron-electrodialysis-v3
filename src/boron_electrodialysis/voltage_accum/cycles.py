"""Production-cycle identity and one-reversal-per-cycle attribution.

A single physical electrode polarity reversal is observed by several membrane
stacks, and their telemetry may be posted as separate supplemental commits.
The calibration engine therefore must decide *which production cycle* a
reversal belongs to instead of trusting the caller's ``batch_key`` grouping.

The production cycle is identified by its causal window start (the boundary
that downstream ingestion already uses).  All commits sharing that boundary are
one cycle, no matter how many stacks or micro shards they are split into.
Within one cycle at most one learning-rate decay is attributed, and the decay
lands on the first commit of the cycle in production order so that every commit
of the cycle observes the same effective learning rate.

A reversal witness that arrives with a production window earlier than the
commits already applied is a late supplemental report: the cycle is still the
same cycle, and the decay must be applied from that cycle's first commit
onward rather than to the current weights only.  ``VoltageAccumService``
replays the surviving commits in production order to enforce that.
"""

from __future__ import annotations


def derive_cycle_key(
    window_start_ms: int,
    window_cutoff_ms: int | None = None,
) -> str:
    """Derive a stable production-cycle identity from the causal window.

    Args:
        window_start_ms: Inclusive start boundary of the production cycle.
        window_cutoff_ms: Optional inclusive cutoff boundary.  It is validated
            for causality but intentionally not part of the identity, because
            a supplemental report may legitimately quote a slightly different
            cutoff for the same production cycle.

    Returns:
        Canonical cycle key shared by every stack report of the same cycle.
    """
    start = int(window_start_ms)
    if window_cutoff_ms is not None and int(window_cutoff_ms) < start:
        raise ValueError("window_cutoff_ms must be >= window_start_ms")
    return f"cycle@{start}"
