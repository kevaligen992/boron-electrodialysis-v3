"""Unit tests for voltage_accum microbatch gradient staging, clipping, and rollback."""

from __future__ import annotations

import unittest

from boron_electrodialysis.brine_cell_ingest.contracts import BrineCellReading
from boron_electrodialysis.fouling_quarantine.contracts import StaleRevisionError
from boron_electrodialysis.stack_shard_merge import StackShardMergeService
from boron_electrodialysis.voltage_accum import (
    VoltageAccumConfig,
    VoltageAccumService,
    clip_l2_gradient,
    compute_l2_norm,
)


def _readings(count: int = 6) -> list[BrineCellReading]:
    return [
        BrineCellReading(
            cell_id=f"CELL-V{idx:02d}",
            stack_id=f"STACK-{(idx % 2) + 1}",
            sample_ts_ms=20_000 + idx * 50,
            boron_mg_l=412.0 + idx * 3.0,
            feed_salinity_g_l=183.0 + idx,
            diluate_salinity_g_l=44.0 + idx * 0.4,
            limiting_current_a_m2=350.0,
            applied_current_a_m2=295.0 + idx,
            stack_voltage_v=28.5,
            conductivity_ms_cm=165.0,
            membrane_resistance_ohm_cm2=4.25,
        )
        for idx in range(count)
    ]


class TestVoltageAccum(unittest.TestCase):
    """Tests for microbatch invariance, L2 clipping, polarity decay, and fencing."""

    def test_microbatch_staging_exact_parity_with_full_batch(self) -> None:
        merger = StackShardMergeService()
        rows = _readings(6)
        full_shard = merger.build_shard_from_readings(rows)
        micro_shards = [
            merger.build_shard_from_readings(rows[i : i + 2])
            for i in range(0, len(rows), 2)
        ]

        svc_full = VoltageAccumService()
        svc_micro = VoltageAccumService()
        r_full = svc_full.step_from_shards([full_shard], membrane_revision=1)
        r_micro = svc_micro.step_from_shards(micro_shards, membrane_revision=1)

        self.assertEqual(r_full.gradient, r_micro.gradient)
        self.assertEqual(r_full.updated_weights, r_micro.updated_weights)
        self.assertEqual(r_full.total_cells, r_micro.total_cells)

    def test_l2_gradient_clipping_caps_norm_preserving_direction(self) -> None:
        clipped, raw_norm, clipped_norm, was_clipped = clip_l2_gradient(
            (3.0, 4.0, 0.0), max_norm=0.5
        )
        self.assertTrue(was_clipped)
        self.assertAlmostEqual(raw_norm, 5.0, places=12)
        self.assertAlmostEqual(clipped_norm, 0.5, places=12)
        self.assertAlmostEqual(clipped[0], 0.3, places=12)
        self.assertAlmostEqual(clipped[1], 0.4, places=12)
        self.assertAlmostEqual(compute_l2_norm(clipped), 0.5, places=12)

    def test_polarity_reversal_decays_effective_learning_rate(self) -> None:
        merger = StackShardMergeService()
        shard = merger.build_shard_from_readings(_readings(4))
        cfg = VoltageAccumConfig(base_learning_rate=0.10, polarity_decay_factor=0.80)
        svc = VoltageAccumService(config=cfg)

        step1 = svc.step_from_shards([shard], membrane_revision=1, polarity_reversed=False)
        step2 = svc.step_from_shards([shard], membrane_revision=2, polarity_reversed=True)
        step3 = svc.step_from_shards([shard], membrane_revision=3, polarity_reversed=True)

        self.assertAlmostEqual(step1.effective_lr, 0.10, places=12)
        self.assertAlmostEqual(step2.effective_lr, 0.08, places=12)
        self.assertAlmostEqual(step3.effective_lr, 0.064, places=12)

    def test_stale_revision_staging_and_commit_rejected(self) -> None:
        merger = StackShardMergeService()
        shard = merger.build_shard_from_readings(_readings(3))
        svc = VoltageAccumService()
        svc.step_from_shards([shard], membrane_revision=2)

        with self.assertRaises(StaleRevisionError):
            svc.stage_microbatch_shard(shard, membrane_revision=1)
        with self.assertRaises(StaleRevisionError):
            svc.commit_step(membrane_revision=2)

    def test_rollback_isolates_weights_and_clears_staged_gradients(self) -> None:
        merger = StackShardMergeService()
        rows = _readings(6)
        shard_1 = merger.build_shard_from_readings(rows[:3])
        shard_2 = merger.build_shard_from_readings(rows[3:])
        svc = VoltageAccumService()

        step1 = svc.step_from_shards([shard_1], membrane_revision=1)
        svc.step_from_shards([shard_2], membrane_revision=2, polarity_reversed=True)
        # Stage uncommitted microbatch that must be wiped on rollback.
        svc.stage_microbatch_shard(shard_2, membrane_revision=3)
        self.assertEqual(svc.snapshot_state().staged_cell_count, 3)

        restored = svc.rollback_to_revision(1)
        self.assertEqual(restored.weights, step1.updated_weights)
        self.assertEqual(restored.reversal_count, 0)
        self.assertEqual(restored.staged_cell_count, 0)
        self.assertEqual(svc.active_revision, 1)

    def test_reconstruct_history_attributes_each_cycle_once(self) -> None:
        svc = VoltageAccumService()
        svc.reconstruct_reversal_history(
            (
                (1, "cycle@100", 100, True, 3),
                (2, "cycle@100", 100, True, 2),
                (3, "cycle@200", 200, True, 4),
                (4, "cycle@300", 300, False, 1),
            )
        )
        self.assertEqual(svc.reversal_count, 2)
        self.assertEqual(svc.active_revision, 4)
        self.assertEqual(
            [(key, start) for key, start in svc.reversal_cycle_history()],
            [("cycle@100", 100), ("cycle@200", 200)],
        )

    def test_empty_step_advances_revision_safely(self) -> None:
        svc = VoltageAccumService()
        before = svc.weights
        step = svc.commit_step(membrane_revision=1, polarity_reversed=False)
        self.assertEqual(step.total_cells, 0)
        self.assertEqual(step.updated_weights, before)
        self.assertEqual(svc.active_revision, 1)

    def test_one_reversal_split_across_stacks_decays_once(self) -> None:
        merger = StackShardMergeService()
        rows = _readings(6)
        shard_a = merger.build_shard_from_readings(rows[:2])
        shard_b = merger.build_shard_from_readings(rows[2:4])
        shard_c = merger.build_shard_from_readings(rows[4:])
        cfg = VoltageAccumConfig(base_learning_rate=0.10, polarity_decay_factor=0.85)
        svc = VoltageAccumService(config=cfg)

        steps = [
            svc.step_from_shards([shard], 1 + i, True, cycle_key="cycle@100", cycle_start_ms=100)
            for i, shard in enumerate((shard_a, shard_b, shard_c))
        ]
        self.assertEqual({round(s.effective_lr, 12) for s in steps}, {0.085})
        self.assertEqual(svc.reversal_count, 1)

    def test_last_cycle_reversal_only_decays_after_that_cycle(self) -> None:
        merger = StackShardMergeService()
        rows = _readings(4)
        shard = merger.build_shard_from_readings(rows)
        cfg = VoltageAccumConfig(base_learning_rate=0.10, polarity_decay_factor=0.80)
        svc = VoltageAccumService(config=cfg)

        first = svc.step_from_shards([shard], 1, False, cycle_key="c1", cycle_start_ms=100)
        second = svc.step_from_shards([shard], 2, True, cycle_key="c2", cycle_start_ms=200)
        third = svc.step_from_shards([shard], 3, False, cycle_key="c3", cycle_start_ms=300)

        self.assertAlmostEqual(first.effective_lr, 0.10, places=12)
        self.assertAlmostEqual(second.effective_lr, 0.08, places=12)
        self.assertAlmostEqual(third.effective_lr, 0.08, places=12)
        self.assertEqual(svc.reversal_count, 1)

    def test_late_reversal_witness_replays_whole_cycle(self) -> None:
        merger = StackShardMergeService()
        rows = _readings(4)
        shard = merger.build_shard_from_readings(rows)
        cfg = VoltageAccumConfig(base_learning_rate=0.10, polarity_decay_factor=0.80)
        svc = VoltageAccumService(config=cfg)

        body = svc.step_from_shards([shard], 1, False, cycle_key="c1", cycle_start_ms=100)
        supp = svc.step_from_shards([shard], 2, True, cycle_key="c1", cycle_start_ms=100)

        self.assertAlmostEqual(body.effective_lr, 0.10, places=12)
        # The late witness retroactively decays the whole cycle including body.
        self.assertAlmostEqual(supp.effective_lr, 0.08, places=12)
        self.assertEqual(svc.reversal_count, 1)

    def test_out_of_order_cycle_start_triggers_production_order_replay(self) -> None:
        merger = StackShardMergeService()
        rows = _readings(4)
        shard = merger.build_shard_from_readings(rows)
        cfg = VoltageAccumConfig(base_learning_rate=0.10, polarity_decay_factor=0.80)
        svc = VoltageAccumService(config=cfg)

        svc.step_from_shards([shard], 1, True, cycle_key="c1", cycle_start_ms=100)
        svc.step_from_shards([shard], 2, False, cycle_key="c2", cycle_start_ms=200)
        late = svc.step_from_shards([shard], 3, True, cycle_key="c1", cycle_start_ms=100)

        # c1 already reversed, so the late supplemental report adds no decay,
        # and replay keeps c2 at the same single-decay learning rate.
        self.assertAlmostEqual(late.effective_lr, 0.08, places=12)
        self.assertEqual(svc.reversal_count, 1)

    def test_retracting_sole_reversal_witness_rewinds_decay(self) -> None:
        merger = StackShardMergeService()
        rows = _readings(4)
        shard = merger.build_shard_from_readings(rows)
        cfg = VoltageAccumConfig(base_learning_rate=0.10, polarity_decay_factor=0.80)
        svc = VoltageAccumService(config=cfg)

        svc.step_from_shards([shard], 1, True, cycle_key="c1", cycle_start_ms=100)
        svc.step_from_shards([shard], 2, False, cycle_key="c2", cycle_start_ms=200)
        self.assertEqual(svc.reversal_count, 1)

        restored = svc.retract_revision(1, new_revision=3)
        self.assertEqual(restored.reversal_count, 0)
        self.assertAlmostEqual(restored.effective_lr, 0.10, places=12)

        # Removing the reversal witness leaves exactly c2 applied at the
        # undecayed rate, i.e. the state of a run where c1 never existed.
        reference = VoltageAccumService(config=cfg)
        reference.step_from_shards([shard], 1, False, cycle_key="c2", cycle_start_ms=200)
        self.assertEqual(restored.weights, reference.weights)

    def test_retracting_plain_supplemental_keeps_attribution(self) -> None:
        merger = StackShardMergeService()
        rows = _readings(4)
        shard = merger.build_shard_from_readings(rows)
        cfg = VoltageAccumConfig(base_learning_rate=0.10, polarity_decay_factor=0.80)
        svc = VoltageAccumService(config=cfg)

        svc.step_from_shards([shard], 1, True, cycle_key="c1", cycle_start_ms=100)
        svc.step_from_shards([shard], 2, False, cycle_key="c1", cycle_start_ms=100)
        restored = svc.retract_revision(2, new_revision=3)
        self.assertEqual(restored.reversal_count, 1)
        self.assertAlmostEqual(restored.effective_lr, 0.08, places=12)

    def test_retraction_state_equals_never_reported_production_order(self) -> None:
        merger = StackShardMergeService()
        rows = _readings(6)
        shards = [merger.build_shard_from_readings(rows[i : i + 2]) for i in range(0, 6, 2)]
        cfg = VoltageAccumConfig(base_learning_rate=0.09, polarity_decay_factor=0.7)

        reference = VoltageAccumService(config=cfg)
        reference.step_from_shards([shards[0]], 1, False, cycle_key="c1", cycle_start_ms=100)
        reference.step_from_shards([shards[2]], 2, True, cycle_key="c2", cycle_start_ms=200)

        svc = VoltageAccumService(config=cfg)
        svc.step_from_shards([shards[0]], 1, False, cycle_key="c1", cycle_start_ms=100)
        svc.step_from_shards([shards[1]], 2, True, cycle_key="c1", cycle_start_ms=100)
        svc.step_from_shards([shards[2]], 3, True, cycle_key="c2", cycle_start_ms=200)
        svc.retract_revision(2, new_revision=4)

        self.assertEqual(svc.weights, reference.weights)
        self.assertEqual(svc.reversal_count, reference.reversal_count)

    def test_rollback_restores_reversal_history_exactly(self) -> None:
        merger = StackShardMergeService()
        rows = _readings(6)
        shards = [merger.build_shard_from_readings(rows[i : i + 2]) for i in range(0, 6, 2)]
        cfg = VoltageAccumConfig(base_learning_rate=0.10, polarity_decay_factor=0.75)
        svc = VoltageAccumService(config=cfg)

        step1 = svc.step_from_shards([shards[0]], 1, True, cycle_key="c1", cycle_start_ms=100)
        svc.step_from_shards([shards[1]], 2, False, cycle_key="c2", cycle_start_ms=200)
        svc.step_from_shards([shards[2]], 3, True, cycle_key="c3", cycle_start_ms=300)
        self.assertEqual(svc.reversal_count, 2)

        restored = svc.rollback_to_revision(1)
        self.assertEqual(restored.reversal_count, 1)
        self.assertEqual(restored.weights, step1.updated_weights)
        self.assertEqual(restored.effective_lr, step1.effective_lr)

        # Rolling forward after rollback with a new commit keeps attribution exact.
        svc.step_from_shards([shards[1]], 4, False, cycle_key="c2", cycle_start_ms=200)
        self.assertEqual(svc.reversal_count, 1)

    def test_rollback_before_retraction_resurrects_retracted_step(self) -> None:
        merger = StackShardMergeService()
        rows = _readings(4)
        shard = merger.build_shard_from_readings(rows)
        cfg = VoltageAccumConfig(base_learning_rate=0.10, polarity_decay_factor=0.80)
        svc = VoltageAccumService(config=cfg)

        before = svc.step_from_shards([shard], 1, True, cycle_key="c1", cycle_start_ms=100)
        svc.step_from_shards([shard], 2, False, cycle_key="c2", cycle_start_ms=200)
        retracted = svc.retract_revision(1, new_revision=3)
        self.assertEqual(retracted.reversal_count, 0)
        self.assertNotEqual(before.updated_weights, retracted.weights)

        # Rolling back before the retraction event restores the original step.
        restored = svc.rollback_to_revision(2)
        self.assertEqual(restored.reversal_count, 1)
        self.assertEqual(svc.active_revision, 2)
        # Progressing again after that rollback matches a schedule that never
        # retracted c1.
        svc.step_from_shards([shard], 7, False, cycle_key="c2", cycle_start_ms=200)
        reference = VoltageAccumService(config=cfg)
        reference.step_from_shards([shard], 1, True, cycle_key="c1", cycle_start_ms=100)
        reference.step_from_shards([shard], 2, False, cycle_key="c2", cycle_start_ms=200)
        reference.step_from_shards([shard], 7, False, cycle_key="c2", cycle_start_ms=200)
        self.assertEqual(svc.weights, reference.weights)
        self.assertEqual(svc.reversal_count, reference.reversal_count)

    def test_retraction_after_retraction_replays_cleanly(self) -> None:
        merger = StackShardMergeService()
        rows = _readings(6)
        shards = [merger.build_shard_from_readings(rows[i : i + 2]) for i in range(0, 6, 2)]
        cfg = VoltageAccumConfig(base_learning_rate=0.10, polarity_decay_factor=0.80)
        svc = VoltageAccumService(config=cfg)

        svc.step_from_shards([shards[0]], 1, False, cycle_key="c1", cycle_start_ms=100)
        svc.step_from_shards([shards[1]], 2, True, cycle_key="c1", cycle_start_ms=100)
        svc.step_from_shards([shards[2]], 3, True, cycle_key="c2", cycle_start_ms=200)
        self.assertEqual(svc.reversal_count, 2)

        svc.retract_revision(2, new_revision=4)
        self.assertEqual(svc.reversal_count, 1)
        svc.retract_revision(1, new_revision=5)
        self.assertEqual(svc.reversal_count, 1)
        svc.retract_revision(3, new_revision=6)
        self.assertEqual(svc.reversal_count, 0)
        self.assertAlmostEqual(svc.snapshot_state().effective_lr, 0.10, places=12)



if __name__ == "__main__":
    unittest.main()
