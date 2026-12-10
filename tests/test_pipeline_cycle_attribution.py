"""Integration tests for production-cycle polarity attribution across the pipeline."""

from __future__ import annotations

import unittest

from boron_electrodialysis.desalt_verifier import generate_synthetic_readings
from boron_electrodialysis.pipeline import ElectrodialysisPipeline


BASE_TS = 1_733_700_000_000


def _rows(count: int, seed: int = 9804, base_ts: int = BASE_TS) -> list[dict[str, object]]:
    return [
        r.to_dict()
        for r in generate_synthetic_readings(count, base_ts_ms=base_ts, seed=seed)
    ]


class TestPipelineCycleAttribution(unittest.TestCase):
    """A reversal reported by many stacks must decay the learning rate once."""

    def _pipeline(self) -> ElectrodialysisPipeline:
        return ElectrodialysisPipeline(":memory:")

    def test_split_stack_reports_decay_once(self) -> None:
        pipeline = self._pipeline()
        try:
            results = [
                pipeline.commit_stack_batch(
                    f"split-{i}",
                    _rows(2, seed=10 + i),
                    BASE_TS,
                    BASE_TS + 20_000,
                    polarity_reversed=True,
                    micro_chunk_size=1,
                )
                for i in range(3)
            ]
            lrs = {round(r["voltage_step"]["effective_lr"], 12) for r in results}
            self.assertEqual(lrs, {round(0.08 * 0.85, 12)})
            self.assertEqual(pipeline.accum.reversal_count, 1)
            self.assertEqual({r["cycle_key"] for r in results}, {f"cycle@{BASE_TS}"})
        finally:
            pipeline.close()

    def test_single_full_batch_and_retry_agree_on_decay(self) -> None:
        rows = _rows(6, seed=42)
        single = self._pipeline()
        batched = self._pipeline()
        try:
            single_res = single.commit_stack_batch(
                "single", rows, BASE_TS, BASE_TS + 20_000, polarity_reversed=True
            )
            batched_res = [
                batched.commit_stack_batch(
                    f"batch-{i}", rows[i : i + 2], BASE_TS, BASE_TS + 20_000,
                    polarity_reversed=True, micro_chunk_size=1,
                )
                for i in range(0, len(rows), 2)
            ]
            # Idempotent retry of an already committed key must not decay again.
            retry = batched.commit_stack_batch(
                "batch-0", rows[:2], BASE_TS, BASE_TS + 20_000, polarity_reversed=True
            )
            self.assertTrue(retry["idempotent_replay"])
            # A reversal reported by many stacks decays the rate exactly once,
            # so every schedule observes the same effective learning rate and
            # reversal count.
            self.assertEqual(
                {round(r["voltage_step"]["effective_lr"], 12) for r in batched_res}
                | {round(single_res["voltage_step"]["effective_lr"], 12)},
                {round(0.08 * 0.85, 12)},
            )
            self.assertEqual(single.accum.reversal_count, batched.accum.reversal_count)
            self.assertEqual(batched.accum.reversal_count, 1)
        finally:
            single.close()
            batched.close()

    def test_supplemental_before_body_is_same_cycle(self) -> None:
        pipeline = self._pipeline()
        try:
            supp = pipeline.commit_stack_batch(
                "supp", _rows(2, seed=7), BASE_TS, BASE_TS + 20_000, polarity_reversed=True
            )
            body = pipeline.commit_stack_batch(
                "body", _rows(4, seed=8), BASE_TS, BASE_TS + 20_000, polarity_reversed=False
            )
            self.assertEqual(supp["voltage_step"]["effective_lr"], body["voltage_step"]["effective_lr"])
            self.assertEqual(pipeline.accum.reversal_count, 1)
        finally:
            pipeline.close()

    def test_distinct_cycles_each_decay_once(self) -> None:
        pipeline = self._pipeline()
        try:
            first = pipeline.commit_stack_batch(
                "c1", _rows(3, seed=1), BASE_TS, BASE_TS + 20_000, polarity_reversed=True
            )
            second = pipeline.commit_stack_batch(
                "c2", _rows(3, seed=2), BASE_TS + 20_000, BASE_TS + 40_000, polarity_reversed=True
            )
            expected = 0.08 * 0.85 * 0.85
            self.assertAlmostEqual(first["voltage_step"]["effective_lr"], 0.08 * 0.85, places=12)
            self.assertAlmostEqual(second["voltage_step"]["effective_lr"], expected, places=12)
            self.assertEqual(pipeline.accum.reversal_count, 2)
        finally:
            pipeline.close()

    def test_retract_reversal_witness_matches_clean_production_order(self) -> None:
        clean = self._pipeline()
        faulty = self._pipeline()
        try:
            clean.commit_stack_batch(
                "c1", _rows(4, seed=1), BASE_TS, BASE_TS + 20_000, polarity_reversed=False
            )
            clean.commit_stack_batch(
                "c2", _rows(3, seed=2, base_ts=BASE_TS + 20_000), BASE_TS + 20_000,
                BASE_TS + 40_000, polarity_reversed=True,
            )

            faulty.commit_stack_batch(
                "c1", _rows(4, seed=1), BASE_TS, BASE_TS + 20_000, polarity_reversed=False
            )
            faulty.commit_stack_batch(
                "c1-supp", _rows(2, seed=3), BASE_TS, BASE_TS + 20_000, polarity_reversed=True
            )
            faulty.commit_stack_batch(
                "c2", _rows(3, seed=2, base_ts=BASE_TS + 20_000), BASE_TS + 20_000,
                BASE_TS + 40_000, polarity_reversed=True,
            )
            faulted = faulty.accum.snapshot_state()
            self.assertEqual(faulted.reversal_count, 2)

            retracted = faulty.retract_stack_batch("c1-supp")
            self.assertEqual(retracted["weights"]["reversal_count"], 1)
            self.assertEqual(faulty.accum.weights, clean.accum.weights)
            self.assertEqual(faulty.accum.reversal_count, clean.accum.reversal_count)
        finally:
            clean.close()
            faulty.close()

    def test_rollback_restores_reversal_count_for_target_revision(self) -> None:
        pipeline = self._pipeline()
        try:
            pipeline.commit_stack_batch(
                "c1", _rows(3, seed=1), BASE_TS, BASE_TS + 20_000, polarity_reversed=False
            )
            pipeline.commit_stack_batch(
                "c2", _rows(3, seed=2), BASE_TS + 20_000, BASE_TS + 40_000, polarity_reversed=True
            )
            third = pipeline.commit_stack_batch(
                "c3", _rows(3, seed=3), BASE_TS + 40_000, BASE_TS + 60_000, polarity_reversed=True
            )
            self.assertEqual(third["voltage_step"]["effective_lr"], 0.08 * (0.85 ** 2))
            self.assertEqual(pipeline.accum.reversal_count, 2)

            rolled = pipeline.rollback_revision(1)
            self.assertEqual(rolled["weights"]["reversal_count"], 0)
            self.assertAlmostEqual(rolled["weights"]["effective_lr"], 0.08, places=12)
        finally:
            pipeline.close()

    def test_rollback_after_out_of_order_supplemental(self) -> None:
        pipeline = self._pipeline()
        try:
            pipeline.commit_stack_batch(
                "c1", _rows(3, seed=1), BASE_TS, BASE_TS + 20_000, polarity_reversed=False
            )
            pipeline.commit_stack_batch(
                "c2", _rows(3, seed=2), BASE_TS + 20_000, BASE_TS + 40_000, polarity_reversed=True
            )
            pipeline.commit_stack_batch(
                "c1-supp", _rows(2, seed=3), BASE_TS, BASE_TS + 20_000, polarity_reversed=True
            )
            self.assertEqual(pipeline.accum.reversal_count, 2)

            rolled = pipeline.rollback_revision(2)
            # Revision 2 is the c2 manifest; the c1 supplemental (rev 3) is gone.
            self.assertEqual(rolled["weights"]["reversal_count"], 1)
            self.assertAlmostEqual(rolled["weights"]["effective_lr"], 0.08 * 0.85, places=12)
        finally:
            pipeline.close()


if __name__ == "__main__":
    unittest.main()
