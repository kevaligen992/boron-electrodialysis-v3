# Electrodialysis Boron Extraction & Desalination Calibration Design

## 1. Problem Context

In high-salinity salt-lake brine electrodialysis, dozens of ion-exchange membrane stacks report per-cell boron concentration, feed/diluate salinity, limiting current density, applied current, stack voltage, conductivity, and membrane resistance across asynchronous telemetry collectors. Downstream calibration of desalination efficiency weights faces five recurring numerical and state-consistency hazards:

- Future telemetry timestamps arriving early across collector clocks and leaking into an active cycle window.
- Acid-wash flush rows, disabled membrane slots, and zero-padded fixed-width records distorting cell counts, dispersion statistics, or weight updates.
- Large baseline salinity offsets causing floating-point cancellation when computing centered variance, or constant-reading cycles dividing by zero.
- Floating-point non-associativity causing single-item, microbatch, full-batch, reversed, shuffled, and sharded runs to diverge, and causing floating-point residual drift after late-shard retraction.
- Stale concurrent writers or rolled-back revisions leaving residual gradients or fouling holds inside downstream accumulators.

## 2. Layered DAG Architecture

All seven business modules live under `src/boron_electrodialysis/` with strict acyclic dependencies and public facade boundaries (`__init__.py`, `contracts.py`, `service.py`):

- Layer 0: `brine_cell_ingest` — causal cycle-window fencing (`window_start_ms <= sample_ts_ms <= window_cutoff_ms`), mask/padding/acid-wash exclusion, sentinel validation, deduplication, and canonical `(stack_id, cell_id, sample_ts_ms)` ordering.
- Layer 1: `ion_flux_align` — shifted centered dispersion scaling anchored to the invariant minimum of each active channel, zero-spread and empty-stack protection, and max-shifted exponential polarization weighting.
- Layer 2: `stack_shard_merge` — exact rational (`fractions.Fraction`) fixed-lattice quantization reducer guaranteeing exact associative/commutative merging across arbitrary partition schedules and exact subtraction on retraction.
- Layer 2: `fouling_quarantine` — robust median/MAD membrane resistance outlier detection, smooth attenuation vs. hard quarantine holds, max-shifted extreme conductivity score normalization, and strict revision gating.
- Layer 3: `voltage_accum` — exact additive microbatch gradient staging, Euclidean L2 norm clipping, production-cycle polarity-reversal exponential learning-rate decay, and revision snapshot rollback.
- Layer 4: `membrane_wal_store` — SQLite WAL checkpoint ledger managing `membrane_revisions`, `stack_commits`, and `fouling_holds` with `BEGIN IMMEDIATE` optimistic concurrency, idempotent batch keys, retraction, and rollback.
- Layer 5: `desalt_verifier` — automated multi-schedule invariance suite, fault-replay suite, and `tracemalloc` bounded linear-memory probe.

## 3. Production-Cycle Polarity Attribution

A physical electrode reversal is one event, but it is observed by many
membrane stacks whose telemetry arrives asynchronously as main-body and
supplemental commits. Attributing decay per commit double-decays the learning
rate; attributing it only to whatever is currently staged misses cycles whose
body has not fully arrived.

`voltage_accum` therefore identifies the **production cycle** by the causal
window start (`cycle@<window_start_ms>`, overridable via `batch_key_group`) and
attributes at most one decay per distinct cycle:

- The decay is visible from the first commit of the cycle, in production order.
- A supplemental report that arrives before the body joins the same cycle and
  does not cause a second decay.
- A reversal witness that arrives after later cycles already committed forces
  a production-order replay of the surviving steps, so the earlier cycle's
  weights are corrected without disturbing later attribution.
- The committed steps (cycle identity, start, clean reversal flag, exact
  gradient sum, cell count) are retained in memory; retraction drops one step
  and replays, rollback truncates steps and retraction events and replays.

Consequently single-stack, per-stack splitting, full-batch, and idempotent
retry schedules produce the same effective learning rate and the same weights.
The ledger persists `cycle_key`, `cycle_start_ms`, and `polarity_reversed` on
`stack_commits` so a cold replay can rebuild the same attribution.

## 4. Rollback & Retraction Consistency

When a commit fails mid-flight or an operator issues a rollback to `target_revision`, `ElectrodialysisPipeline` executes an atomic rollback across the SQLite WAL store (`membrane_wal_store`) and all three stateful downstream modules (`stack_shard_merge`, `fouling_quarantine`, and `voltage_accum`). Any staged microbatch gradients, newer fouling holds, and newer shard accumulations are discarded, restoring exact bit-level state at `target_revision`. The accumulator also truncates retraction events recorded after the target, so rolling back across a retraction resurrects the retracted commit alongside the reducer's restored snapshot.

When a previously committed late shard must be retracted without rolling back later healthy commits, `stack_shard_merge` performs exact rational subtraction over the serialized `ExactStackAccumulator` retrieved from `stack_commits`, eliminating floating-point cancellation residue. `voltage_accum` then replays its surviving committed steps in production order, which restores the reversal count and the resulting weights; retracting the sole reversal witness of a cycle rewinds that cycle's decay exactly.

## 5. Phase-2 Extension Opportunities

1. **Multi-stage brine temperature compensation**: Extend `FluxAlignmentConfig` and `IonFluxAlignService` to incorporate Arrhenius viscosity/conductivity corrections across brine temperature profiles.
2. **Persistent snapshot hydration on cold start**: Replay active `stack_commits` and `fouling_holds` from `membrane_wal_store` during `ElectrodialysisPipeline.__init__` so restarted processes reconstruct in-memory accumulators automatically.
3. **Adaptive polarity-reversal scheduling**: Derive recommended reversal intervals from multi-revision fouling resistance slopes persisted in `fouling_holds` and the per-cycle reversal history retained by `voltage_accum`.
