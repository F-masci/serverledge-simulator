"""Policy decisionali deterministiche condivise tra simulatore e Zone Controller reale."""

import numpy as np

from ..contracts import FEATURES_PER_RING, ScalingActionKind, ScalingPolicy
from .codec import ActionCodec


########################
### Hold-only policy ###
########################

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
        """Restituisce sempre l'azione HOLD (indice 0)."""
        return 0


#################################
### Threshold baseline policy ###
#################################

class ThresholdBaselinePolicy(ScalingPolicy):
    """Policy baseline deterministica a soglie stile Kubernetes HPA con finestra di stabilizzazione.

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

    ### Properties ###

    @property
    def scale_out_threshold(self) -> float:
        """Soglia di utilizzazione oltre la quale attivare lo scale-out."""
        return self._scale_out_threshold

    @property
    def scale_in_threshold(self) -> float:
        """Soglia di utilizzazione sotto la quale considerare lo scale-in."""
        return self._scale_in_threshold

    @property
    def scale_in_stabilization_steps(self) -> int:
        """Numero di passi consecutivi a basso carico richiesti prima dello scale-in."""
        return self._scale_in_stabilization_steps

    ### Action selection ###

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        *,
        rng: np.random.Generator,
        deterministic: bool | None = None,
    ) -> int:
        """Seleziona l'azione di scaling valutando prima scale-out, poi scale-in e infine HOLD."""
        # L'encoder concatena gli ultimi `history_length` frame; usa sempre il frame più recente.
        frame_size = len(self._ring_ids) * FEATURES_PER_RING
        latest = np.asarray(obs, dtype=np.float32)[-frame_size:]
        mask = np.asarray(action_mask, dtype=bool)

        loads, rejections_log = self._update_ring_metrics(latest)

        # Priorità 1: scale-out sul ring più sotto pressione (rifiuti o utilizzazione >= soglia).
        if (scale_out_idx := self._select_scale_out(loads, rejections_log, mask)) is not None:
            return scale_out_idx

        # Priorità 2: scale-in sul ring meno carico che ha superato la finestra di stabilizzazione.
        if (scale_in_idx := self._select_scale_in(loads, mask)) is not None:
            return scale_in_idx

        return 0

    ### Helpers ###

    def _update_ring_metrics(self, latest: np.ndarray) -> tuple[dict[str, float], dict[str, float]]:
        """Estrae carico e rifiuti dall'ultimo frame e aggiorna la finestra di stabilizzazione."""
        loads: dict[str, float] = {}
        rejections_log: dict[str, float] = {}

        for idx, ring_id in enumerate(self._ring_ids):
            base = idx * FEATURES_PER_RING
            backlog_log = float(latest[base + 1])
            load = float(max(latest[base + 3], latest[base + 4]))
            rej_log = float(latest[base + 12])

            loads[ring_id] = load
            rejections_log[ring_id] = rej_log

            if load <= self._scale_in_threshold and backlog_log <= 0.0 and rej_log <= 0.0:
                self._low_load_streak[ring_id] += 1
            else:
                self._low_load_streak[ring_id] = 0

        return loads, rejections_log

    def _select_scale_out(
        self,
        loads: dict[str, float],
        rejections_log: dict[str, float],
        mask: np.ndarray,
    ) -> int | None:
        """Restituisce l'indice dell'azione di scale-out più urgente ammissibile, se presente."""
        best_idx: int | None = None
        best_score = -1.0

        for ring_id in self._ring_ids:
            load = loads[ring_id]
            rej_log = rejections_log[ring_id]
            if load < self._scale_out_threshold and rej_log <= 0.0:
                continue

            desired_step = 2 if (self._max_scale_step > 1 and rej_log >= np.log1p(5.0)) else 1
            desired_step = min(self._max_scale_step, desired_step)

            # Sceglie il passo più grande ammissibile fino a desired_step.
            chosen_idx = next(
                (
                    cand
                    for step in range(desired_step, 0, -1)
                    if mask[cand := self._codec.encode(ScalingActionKind.SCALE_OUT, ring_id, step)]
                ),
                None,
            )

            pressure = load + rej_log
            if chosen_idx is not None and pressure > best_score:
                best_idx = chosen_idx
                best_score = pressure

        return best_idx

    def _select_scale_in(self, loads: dict[str, float], mask: np.ndarray) -> int | None:
        """Restituisce l'indice dell'azione di scale-in sul ring meno carico stabilizzato, se presente."""
        best_idx: int | None = None
        best_ring: str | None = None
        best_load = float('inf')

        for ring_id in self._ring_ids:
            if self._low_load_streak[ring_id] < self._scale_in_stabilization_steps:
                continue

            load = loads[ring_id]
            action_idx = self._codec.encode(ScalingActionKind.SCALE_IN, ring_id, 1)
            if mask[action_idx] and load < best_load:
                best_idx = action_idx
                best_ring = ring_id
                best_load = load

        if best_idx is not None and best_ring is not None:
            self._low_load_streak[best_ring] = 0
            return best_idx

        return None
