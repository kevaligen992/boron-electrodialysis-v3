"""Microbatch gradient accumulator with L2 clipping, polarity decay, and rollback.

Polarity-reversal attribution is per **production cycle**, not per commit.  A
single physical electrode reversal may be observed by several membrane stacks
and posted as several supplemental commits; all of them share the cycle
identified by the causal window start, and exactly one learning-rate decay is
attributed to that cycle.  The decay applies to every commit of the cycle, so
single-stack, microbatch, full-batch and retried reporting schedules converge
to the same calibrated weights.

The accumulator keeps the committed steps of the active revision history in
memory together with retraction bookkeeping:

* A retraction removes one step from production without undoing later healthy
  commits; the surviving steps replay in production order, so reversing the
  only reversal witness of a cycle also rewinds that decay.
* A rollback restores the steps and retraction events that existed at the
  target revision, so both the reversal count and the resulting weights return
  to the production-order state of that revision.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Iterable, Sequence

from boron_electrodialysis.fouling_quarantine.contracts import StaleRevisionError
from boron_electrodialysis.stack_shard_merge.contracts import (
    ExactStackAccumulator,
    ReducedStackReport,
)

from .contracts import (
    AccumulatedStepResult,
    VoltageAccumConfig,
    VoltageWeightState,
)


def compute_l2_norm(vector: Sequence[float]) -> float:
    """Compute overflow-safe Euclidean norm of a finite numeric vector."""
    if not vector:
        return 0.0
    max_abs = max(abs(x) for x in vector)
    if max_abs == 0.0:
        return 0.0
    scaled_sq = math.fsum((x / max_abs) ** 2 for x in vector)
    return max_abs * math.sqrt(scaled_sq)


def clip_l2_gradient(
    gradient: tuple[float, float, float],
    max_norm: float,
) -> tuple[tuple[float, float, float], float, float, bool]:
    """Clip a 3D gradient vector to max_norm along its Euclidean direction."""
    if max_norm <= 0.0:
        raise ValueError("max_norm must be positive")
    raw_norm = compute_l2_norm(gradient)
    if raw_norm <= max_norm or raw_norm == 0.0:
        return gradient, raw_norm, raw_norm, False
    scale = max_norm / raw_norm
    clipped = (
        gradient[0] * scale,
        gradient[1] * scale,
        gradient[2] * scale,
    )
    return clipped, raw_norm, compute_l2_norm(clipped), True


@dataclass(frozen=True)
class _CommittedStep:
    """Immutable record of one committed calibration step for exact replay."""

    revision: int
    cycle_key: str
    cycle_start_ms: int
    polarity_reversed: bool
    cell_count: int
    grad_sum: tuple[Fraction, Fraction, Fraction]


@dataclass(frozen=True)
class _StepOutcome:
    eff_lr: float
    gradient: tuple[float, float, float]
    raw_norm: float
    clipped_norm: float
    was_clipped: bool


@dataclass(frozen=True)
class _HistorySnapshot:
    """Failure-recovery snapshot of committed steps and retraction events."""

    steps: dict[int, _CommittedStep]
    retractions: tuple[tuple[int, int], ...]


class VoltageAccumService:
    """Accumulates microbatch desalination gradients with strict revision fencing."""

    def __init__(
        self,
        config: VoltageAccumConfig | None = None,
        initial_weights: tuple[float, float, float] = (0.50, 0.30, 0.20),
    ) -> None:
        self._config = config or VoltageAccumConfig()
        self._initial_weights = initial_weights
        self._weights = initial_weights
        self._active_revision = 0
        self._reversal_count = 0
        self._staged_cells = 0
        self._staged_grad: list[Fraction] = [
            Fraction(0, 1),
            Fraction(0, 1),
            Fraction(0, 1),
        ]
        self._steps: dict[int, _CommittedStep] = {}
        self._retractions: tuple[tuple[int, int], ...] = ()
        self._cycle_keys: set[str] = set()
        self._last_cycle_start: int | None = None

    @property
    def config(self) -> VoltageAccumConfig:
        """Return immutable accumulator configuration."""
        return self._config

    @property
    def active_revision(self) -> int:
        """Return current committed membrane revision."""
        return self._active_revision

    @property
    def weights(self) -> tuple[float, float, float]:
        """Return current calibrated desalination weights."""
        return self._weights

    @property
    def reversal_count(self) -> int:
        """Return the number of distinct production cycles that reversed."""
        return self._reversal_count

    def _effective_lr(self, reversal_count: int) -> float:
        return self._config.base_learning_rate * (
            self._config.polarity_decay_factor ** reversal_count
        )

    def snapshot_state(self) -> VoltageWeightState:
        """Capture immutable state snapshot of current accumulator."""
        return VoltageWeightState(
            membrane_revision=self._active_revision,
            weights=self._weights,
            reversal_count=self._reversal_count,
            effective_lr=self._effective_lr(self._reversal_count),
            staged_cell_count=self._staged_cells,
        )

    def _guard_revision(self, membrane_revision: int) -> None:
        if membrane_revision < self._active_revision:
            raise StaleRevisionError(
                f"stale accumulator revision {membrane_revision} < active {self._active_revision}"
            )

    def _quantize(self, value: float) -> Fraction:
        return Fraction(
            round(value * self._config.quantize_scale),
            self._config.quantize_scale,
        )

    def _shard_exact_grad_sum(
        self,
        shard: ExactStackAccumulator,
    ) -> tuple[Fraction, Fraction, Fraction]:
        """Compute exact additive per-cell gradient sum for a reduced shard.

        Because each term is strictly linear in the shard's exact sums and count,
        summing gradients across microbatches of any size equals computing the
        gradient directly over the merged full batch.
        """
        if shard.count == 0:
            return Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)

        target_q = self._quantize(self._config.target_desalination_rate)
        count_q = Fraction(shard.count, 1)
        # Residual desalination error summed over cells in shard
        desalt_err_sum = shard.desalt_sum - (target_q * count_q)
        # Boron transport sensitivity relative to nominal 300 mg/L*desalt baseline
        boron_scale = Fraction(1, 300)
        g0 = (shard.boron_flux_sum * boron_scale) - (target_q * count_q)
        # Weighted vs unweighted desalination imbalance
        g1 = desalt_err_sum + (shard.weighted_desalt_sum - shard.desalt_sum)
        # Current efficiency deviation relative to 0.70 nominal efficiency
        eff_target = Fraction(7, 10)
        g2 = shard.current_eff_sum - (eff_target * count_q)
        return g0, g1, g2

    def stage_microbatch_shard(
        self,
        shard: ExactStackAccumulator,
        membrane_revision: int,
    ) -> int:
        """Stage one microbatch shard into the exact rational gradient buffer."""
        self._guard_revision(membrane_revision)
        if shard.count == 0:
            return self._staged_cells
        g0, g1, g2 = self._shard_exact_grad_sum(shard)
        self._staged_grad[0] += g0
        self._staged_grad[1] += g1
        self._staged_grad[2] += g2
        self._staged_cells += shard.count
        return self._staged_cells

    def clear_staged(self) -> None:
        """Discard uncommitted microbatch gradients without altering weights."""
        self._staged_cells = 0
        self._staged_grad = [Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)]

    def _apply_gradient_step(
        self,
        weights: tuple[float, float, float],
        grad_sum: tuple[Fraction, Fraction, Fraction],
        cell_count: int,
        eff_lr: float,
    ) -> tuple[tuple[float, float, float], _StepOutcome]:
        """Apply one clipped gradient step; used both live and during replay."""
        if cell_count == 0:
            return weights, _StepOutcome(eff_lr, (0.0, 0.0, 0.0), 0.0, 0.0, False)
        denom = Fraction(cell_count, 1)
        mean_grad = (
            float(grad_sum[0] / denom),
            float(grad_sum[1] / denom),
            float(grad_sum[2] / denom),
        )
        clipped_grad, raw_norm, clipped_norm, was_clipped = clip_l2_gradient(
            mean_grad,
            max_norm=self._config.max_grad_norm,
        )
        decay_mult = 1.0 - (self._config.weight_decay * eff_lr)
        updated = (
            (weights[0] * decay_mult) - (eff_lr * clipped_grad[0]),
            (weights[1] * decay_mult) - (eff_lr * clipped_grad[1]),
            (weights[2] * decay_mult) - (eff_lr * clipped_grad[2]),
        )
        outcome = _StepOutcome(eff_lr, clipped_grad, raw_norm, clipped_norm, was_clipped)
        return updated, outcome

    def _ordered_steps(self) -> list[_CommittedStep]:
        retired = {orig for _event, orig in self._retractions}
        return sorted(
            (step for rev, step in self._steps.items() if rev not in retired),
            key=lambda r: (r.cycle_start_ms, r.revision),
        )

    def _replay(self) -> dict[int, _StepOutcome]:
        """Rebuild weights and reversal attribution from active committed steps.

        Steps replay in production order (cycle start, then revision).  Each
        distinct reversed cycle contributes exactly one decay, applied from the
        first step of that cycle onward, so a reversal reported by several
        stacks is never decayed more than once.
        """
        steps = self._ordered_steps()
        reversed_cycles = {s.cycle_key for s in steps if s.polarity_reversed}
        weights = self._initial_weights
        reversal_count = 0
        seen: set[str] = set()
        outcomes: dict[int, _StepOutcome] = {}
        for step in steps:
            if step.cycle_key not in seen:
                seen.add(step.cycle_key)
                if step.cycle_key in reversed_cycles:
                    reversal_count += 1
            eff_lr = self._effective_lr(reversal_count)
            weights, outcomes[step.revision] = self._apply_gradient_step(
                weights, step.grad_sum, step.cell_count, eff_lr
            )
        self._weights = weights
        self._reversal_count = reversal_count
        self._cycle_keys = seen
        self._last_cycle_start = steps[-1].cycle_start_ms if steps else None
        return outcomes

    def _can_append(self, step: _CommittedStep) -> bool:
        """Return True when an incremental step is equivalent to a full replay."""
        if self._last_cycle_start is not None and step.cycle_start_ms < self._last_cycle_start:
            return False
        # A late reversal witness inside an already-seen cycle must decay the
        # whole cycle retroactively, so it requires replay.
        if step.polarity_reversed and step.cycle_key in self._cycle_keys:
            return False
        return True

    def _append(self, step: _CommittedStep) -> _StepOutcome:
        self._steps[step.revision] = step
        if step.cycle_key not in self._cycle_keys:
            self._cycle_keys.add(step.cycle_key)
            if step.polarity_reversed:
                self._reversal_count += 1
        eff_lr = self._effective_lr(self._reversal_count)
        self._weights, outcome = self._apply_gradient_step(
            self._weights, step.grad_sum, step.cell_count, eff_lr
        )
        if self._last_cycle_start is None:
            self._last_cycle_start = step.cycle_start_ms
        else:
            self._last_cycle_start = max(self._last_cycle_start, step.cycle_start_ms)
        return outcome

    def commit_step(
        self,
        membrane_revision: int,
        polarity_reversed: bool = False,
        cycle_key: str | None = None,
        cycle_start_ms: int | None = None,
    ) -> AccumulatedStepResult:
        """Apply L2 clipping and per-production-cycle polarity decay.

        Args:
            membrane_revision: Strictly advancing ledger revision.
            polarity_reversed: Whether this report observed an electrode
                polarity reversal.
            cycle_key: Production cycle identity.  When omitted, each commit is
                treated as its own cycle, preserving the per-commit decay
                contract for direct accumulator users.
            cycle_start_ms: Production cycle causal start used for replay
                ordering.  Defaults to the revision when ``cycle_key`` is
                omitted, or to ``0`` otherwise.
        """
        if membrane_revision <= self._active_revision:
            raise StaleRevisionError(
                f"commit revision {membrane_revision} must exceed active {self._active_revision}"
            )

        # Without a causal start, fall back to the monotonic revision so
        # repeated commits still append instead of forcing a replay.
        cycle = f"revision:{membrane_revision}" if cycle_key is None else cycle_key
        start = membrane_revision if cycle_start_ms is None else int(cycle_start_ms)

        step = _CommittedStep(
            revision=membrane_revision,
            cycle_key=cycle,
            cycle_start_ms=start,
            polarity_reversed=bool(polarity_reversed),
            cell_count=self._staged_cells,
            grad_sum=(
                self._staged_grad[0],
                self._staged_grad[1],
                self._staged_grad[2],
            ),
        )
        total_cells = self._staged_cells
        self.clear_staged()
        self._active_revision = membrane_revision

        if self._can_append(step):
            outcome = self._append(step)
        else:
            self._steps[step.revision] = step
            outcomes = self._replay()
            outcome = outcomes.get(
                membrane_revision,
                _StepOutcome(self._effective_lr(self._reversal_count), (0.0, 0.0, 0.0), 0.0, 0.0, False),
            )

        return AccumulatedStepResult(
            membrane_revision=membrane_revision,
            total_cells=total_cells,
            raw_grad_norm=outcome.raw_norm,
            clipped_grad_norm=outcome.clipped_norm,
            was_clipped=outcome.was_clipped,
            polarity_reversed=bool(polarity_reversed),
            effective_lr=outcome.eff_lr,
            gradient=outcome.gradient,
            updated_weights=self._weights,
        )

    def step_from_shards(
        self,
        shards: Iterable[ExactStackAccumulator],
        membrane_revision: int,
        polarity_reversed: bool = False,
        cycle_key: str | None = None,
        cycle_start_ms: int | None = None,
    ) -> AccumulatedStepResult:
        """Stage a sequence of microbatch shards and commit one calibrated step."""
        self._guard_revision(membrane_revision)
        for shard in shards:
            self.stage_microbatch_shard(shard, membrane_revision=membrane_revision)
        return self.commit_step(
            membrane_revision=membrane_revision,
            polarity_reversed=polarity_reversed,
            cycle_key=cycle_key,
            cycle_start_ms=cycle_start_ms,
        )

    def retract_revision(self, retracted_revision: int, new_revision: int) -> VoltageWeightState:
        """Remove one committed step and replay the production-order state.

        Used when a late or faulty report is retracted without undoing later
        healthy commits.  If the retracted step was the only reversal witness
        of its cycle, the reversal count drops and all surviving steps are
        recomputed with the restored learning rate.
        """
        if new_revision <= self._active_revision:
            raise StaleRevisionError(
                f"retraction revision {new_revision} must exceed active {self._active_revision}"
            )
        if retracted_revision not in self._steps:
            raise KeyError(f"unknown committed accumulator revision: {retracted_revision}")
        self._retractions = (*self._retractions, (new_revision, retracted_revision))
        self._active_revision = new_revision
        self.clear_staged()
        self._replay()
        return self.snapshot_state()

    def reconstruct_reversal_history(
        self,
        commits: Iterable[tuple[int, str, int, bool, int]],
    ) -> VoltageWeightState:
        """Rebuild reversal attribution from ledger replay entries.

        Each entry is ``(revision, cycle_key, cycle_start_ms, polarity_reversed,
        cell_count)``.  Reversed cycles are attributed once each, so a reversal
        split across several supplemental stack reports resolves to one decay.
        Used on cold replay when in-memory gradient history is not available.
        """
        self._steps = {
            int(rev): _CommittedStep(
                revision=int(rev),
                cycle_key=str(cycle),
                cycle_start_ms=int(start),
                polarity_reversed=bool(flag),
                cell_count=int(count),
                grad_sum=(Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)),
            )
            for rev, cycle, start, flag, count in commits
        }
        self._retractions = ()
        self._active_revision = max(self._steps, default=0)
        self.clear_staged()
        self._replay()
        return self.snapshot_state()

    def snapshot_history(self) -> _HistorySnapshot:
        """Return committed steps and retraction events for failure recovery."""
        return _HistorySnapshot(steps=dict(self._steps), retractions=self._retractions)

    def restore_history(self, history: _HistorySnapshot) -> VoltageWeightState:
        """Restore committed-step history captured by :meth:`snapshot_history`."""
        self._steps = dict(history.steps)
        self._retractions = history.retractions
        self._active_revision = max(
            [*self._steps, *(event for event, _orig in self._retractions), 0]
        )
        self.clear_staged()
        self._replay()
        return self.snapshot_state()

    def reversal_cycle_history(self) -> tuple[tuple[str, int], ...]:
        """Return ``(cycle_key, cycle_start_ms)`` of every reversed cycle."""
        cycles: dict[str, int] = {}
        for step in self._ordered_steps():
            if step.polarity_reversed:
                cycles.setdefault(step.cycle_key, step.cycle_start_ms)
        return tuple(sorted(cycles.items(), key=lambda item: (item[1], item[0])))

    def predict_desalination_score(self, report: ReducedStackReport) -> float:
        """Predict calibrated desalination efficiency score from a reduced report."""
        w0, w1, w2 = self._weights
        return (
            (w0 * (report.mean_boron_extraction_flux / 300.0))
            + (w1 * report.weighted_desalination_rate)
            + (w2 * report.mean_current_efficiency)
        )

    def rollback_to_revision(self, target_revision: int) -> VoltageWeightState:
        """Restore weights at target_revision and purge staged/newer state.

        Steps committed after the target are discarded, and so are retraction
        events recorded after the target.  Rolling back to a revision that
        preceded a retraction therefore resurrects the retracted step, which is
        what the reducer's revision snapshots restore as well.
        """
        if target_revision < 0 or target_revision > self._active_revision:
            raise KeyError(f"unknown voltage accumulator revision: {target_revision}")
        self._steps = {
            rev: step for rev, step in self._steps.items() if rev <= target_revision
        }
        self._retractions = tuple(
            pair for pair in self._retractions if pair[0] <= target_revision
        )
        self._active_revision = target_revision
        self.clear_staged()
        self._replay()
        return self.snapshot_state()
