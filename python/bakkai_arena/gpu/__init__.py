"""CUDA GPU acceleration subpackage for Bakkai-Mahjong-Arena."""

from __future__ import annotations

from .env import (
    ACT_PASS,
    ACT_RIICHI,
    ACT_RON,
    ACT_TSUMO,
    GPU_ACTION_SPACE,
    GpuMahjaxEnv,
    GpuObservation,
)
from .evaluator import (
    NOT_IN_HAND_SHANTEN,
    SUIT_SIZE,
    GpuHandEvaluator,
    cuda_kernels_available,
)

__all__ = [
    "ACT_PASS",
    "ACT_RIICHI",
    "ACT_RON",
    "ACT_TSUMO",
    "GPU_ACTION_SPACE",
    "NOT_IN_HAND_SHANTEN",
    "SUIT_SIZE",
    "GpuHandEvaluator",
    "GpuMahjaxEnv",
    "GpuObservation",
    "cuda_kernels_available",
]
