"""Microbatch desalination-rate weight gradient accumulation with revision gating."""

from .contracts import (
    AccumulatedStepResult,
    VoltageAccumConfig,
    VoltageWeightState,
)
from .cycles import derive_cycle_key
from .service import (
    VoltageAccumService,
    clip_l2_gradient,
    compute_l2_norm,
)

__all__ = [
    "AccumulatedStepResult",
    "VoltageAccumConfig",
    "VoltageAccumService",
    "VoltageWeightState",
    "clip_l2_gradient",
    "compute_l2_norm",
    "derive_cycle_key",
]
