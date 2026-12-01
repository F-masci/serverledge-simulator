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
    Policy baseline deterministica a soglie stile Kubernetes HPA con finestra di stabilizzazione.

    Legge l'ultimo frame del vettore codificato (`FEATURES_PER_RING` feature per ring:
    offset 1 = `log(1 + backlog)`, 3 = `cpu_utilization`, 4 = `memory_utilization`,
    12 = `log(1 + interval_rejections)`):
      - Scale-out: sul ring più carico oltre `scale_out_threshold` oppure con rifiuti attivi
        nell'intervallo (con passo proporzionale alla pressione entro `max_scale_step`).
      - Scale-in: solo sul ring sotto `scale_in_threshold` senza backlog né rifiuti per
        almeno `scale_in_stabilization_steps` passi consecutivi (evita thrashing).
    """

    def __init__(
        self,
        ring_ids: tuple[str, ...],
        *,
        scale_out_threshold: float = 0.75,
        scale_in_threshold: float = 0.25,
        scale_in_stabilization_steps: int = 3,
        max_scale_step: int = 1,
    ) -> None:
        self._codec = ActionCodec(ring_ids, max_scale_step=max_scale_step)
        self._ring_ids = ring_ids
        self._scale_out_threshold = float(scale_out_threshold)
        self._scale_in_threshold = float(scale_in_threshold)
        self._scale_in_stabilization_steps = max(1, int(scale_in_stabilization_steps))
        self._max_scale_step = max(1, int(max_scale_step))
        self._low_load_streak: dict[str, int] = {rid: 0 for rid in ring_ids}

    @property
    def scale_out_threshold(self) -> float:
        return self._scale_out_threshold

    @property
    def scale_in_threshold(self) -> float:
        return self._scale_in_threshold

    @property
    def scale_in_stabilization_steps(self) -> int:
        return self._scale_in_stabilization_steps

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

        # Aggiorna la finestra di stabilizzazione per ciascun ring.
        loads: dict[str, float] = {}
        rejections_log: dict[str, float] = {}
        for idx, ring_id in enumerate(self._ring_ids):
            base = idx * FEATURES_PER_RING
            backlog_l = float(latest[base + 1])
            load = float(max(latest[base + 3], latest[base + 4]))
            rej_l = float(latest[base + 12])
            loads[ring_id] = load
            rejections_log[ring_id] = rej_l
            if load <= self._scale_in_threshold and backlog_l <= 0.0 and rej_l <= 0.0:
                self._low_load_streak[ring_id] += 1
            else:
                self._low_load_streak[ring_id] = 0

        # Priorità 1: scale-out sul ring più sotto pressione (rifiuti o utilizzazione >= soglia).
        best_out_idx: int | None = None
        best_out_score = -1.0
        for ring_id in self._ring_ids:
            load = loads[ring_id]
            rej_l = rejections_log[ring_id]
            pressure = load + rej_l
            if load < self._scale_out_threshold and rej_l <= 0.0:
                continue
            desired_step = 1
            if self._max_scale_step > 1 and rej_l >= np.log1p(5.0):
                desired_step = min(self._max_scale_step, 2)
            # Sceglie il passo più grande ammissibile fino a desired_step.
            chosen_idx: int | None = None
            for step in range(desired_step, 0, -1):
                cand = self._codec.encode(ScalingActionKind.SCALE_OUT, ring_id, step)
                if mask[cand]:
                    chosen_idx = cand
                    break
            if chosen_idx is not None and pressure > best_out_score:
                best_out_idx = chosen_idx
                best_out_score = pressure
        if best_out_idx is not None:
            return best_out_idx

        # Priorità 2: scale-in sul ring meno carico che ha superato la finestra di stabilizzazione.
        best_in_idx: int | None = None
        best_in_ring: str | None = None
        best_in_load = float('inf')
        for ring_id in self._ring_ids:
            if self._low_load_streak[ring_id] < self._scale_in_stabilization_steps:
                continue
            load = loads[ring_id]
            action_idx = self._codec.encode(ScalingActionKind.SCALE_IN, ring_id, 1)
            if mask[action_idx] and load < best_in_load:
                best_in_idx = action_idx
                best_in_ring = ring_id
                best_in_load = load
        if best_in_idx is not None and best_in_ring is not None:
            self._low_load_streak[best_in_ring] = 0
            return best_in_idx

        return 0
