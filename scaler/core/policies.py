"""Policy decisionali deterministiche condivise tra simulatore e Zone Controller reale."""

from __future__ import annotations

import numpy as np

from ..contracts import FEATURES_PER_RING, ScalingActionKind, ScalingPolicy
from .codec import ActionCodec


class HoldOnlyPolicy(ScalingPolicy):
    """Policy conservativa che seleziona sempre HOLD (utile per dry-run / sola osservazione)."""

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        *,
        rng: np.random.Generator,
        deterministic: bool | None = None,
    ) -> int:
        return 0


class ThresholdBaselinePolicy(ScalingPolicy):
    """
    Policy baseline deterministica a soglie di utilizzazione CPU/memoria.

    Legge l'ultimo frame del vettore codificato (`FEATURES_PER_RING` feature per ring,
    dove gli offset 3 e 4 sono rispettivamente `cpu_utilization` e `memory_utilization`)
    e sceglie lo scale-out sul ring più carico oltre `scale_out_threshold`, oppure lo
    scale-in sul ring meno carico sotto `scale_in_threshold`.
    """

    def __init__(
        self,
        ring_ids: tuple[str, ...],
        *,
        scale_out_threshold: float = 0.75,
        scale_in_threshold: float = 0.25,
        max_scale_step: int = 1,
    ) -> None:
        self._codec = ActionCodec(ring_ids, max_scale_step=max_scale_step)
        self._ring_ids = ring_ids
        self._scale_out_threshold = float(scale_out_threshold)
        self._scale_in_threshold = float(scale_in_threshold)

    @property
    def scale_out_threshold(self) -> float:
        return self._scale_out_threshold

    @property
    def scale_in_threshold(self) -> float:
        return self._scale_in_threshold

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        *,
        rng: np.random.Generator,
        deterministic: bool | None = None,
    ) -> int:
        # L'encoder concatena gli ultimi `history_length` frame; usa sempre il frame più recente.
        frame_size = len(self._ring_ids) * FEATURES_PER_RING
        latest = np.asarray(obs, dtype=np.float32)[-frame_size:]
        mask = np.asarray(action_mask, dtype=bool)

        # Priorità 1: scale-out sul ring più carico oltre soglia se l'azione è ammissibile.
        best_out_idx: int | None = None
        best_out_load = -1.0
        for idx, ring_id in enumerate(self._ring_ids):
            base = idx * FEATURES_PER_RING
            load = float(max(latest[base + 3], latest[base + 4]))
            action_idx = self._codec.encode(ScalingActionKind.SCALE_OUT, ring_id)
            if mask[action_idx] and load >= self._scale_out_threshold and load > best_out_load:
                best_out_idx = action_idx
                best_out_load = load
        if best_out_idx is not None:
            return best_out_idx

        # Priorità 2: scale-in sul ring meno carico sotto soglia se l'azione è ammissibile.
        best_in_idx: int | None = None
        best_in_load = float('inf')
        for idx, ring_id in enumerate(self._ring_ids):
            base = idx * FEATURES_PER_RING
            load = float(max(latest[base + 3], latest[base + 4]))
            action_idx = self._codec.encode(ScalingActionKind.SCALE_IN, ring_id)
            if mask[action_idx] and load <= self._scale_in_threshold and load < best_in_load:
                best_in_idx = action_idx
                best_in_load = load
        if best_in_idx is not None:
            return best_in_idx

        return 0
