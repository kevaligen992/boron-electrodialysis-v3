"""Unit tests for production-cycle reversal attribution helpers."""

from __future__ import annotations

import unittest

from boron_electrodialysis.voltage_accum.cycles import derive_cycle_key


class TestCycleKey(unittest.TestCase):
    """Tests for causal production-cycle identity derivation."""

    def test_same_window_start_is_same_cycle(self) -> None:
        self.assertEqual(derive_cycle_key(1_000), derive_cycle_key(1_000, 9_000))

    def test_cycle_identity_ignores_cutoff_only_start_matters(self) -> None:
        a = derive_cycle_key(1_000, 5_000)
        b = derive_cycle_key(1_000, 6_000)
        self.assertEqual(a, b)

    def test_distinct_window_starts_are_distinct_cycles(self) -> None:
        self.assertNotEqual(derive_cycle_key(1_000), derive_cycle_key(2_000))

    def test_inverted_window_rejected(self) -> None:
        with self.assertRaises(ValueError):
            derive_cycle_key(2_000, 1_000)


if __name__ == "__main__":
    unittest.main()
