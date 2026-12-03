"""Codifica e decodifica dello spazio discreto (1 + 2R) e della maschera di ammissibilità."""

import numpy as np

from ..contracts import RingObservation, ScalingActionKind, ZoneObservation


####################
### Action codec ###
####################

class ActionCodec:
    """Traduce tra indice discreto 0..(2*R*K) e tripla (ScalingActionKind, ring_id, count).

    Dove `K = max_scale_step` (>= 1, default 1) è il numero massimo di nodi scalabili
    in un singolo passo decisionale. Con `max_scale_step = 1`, lo spazio coincide
    con `1 + 2R`:
        - `0` -> `(ScalingActionKind.HOLD, None, 1)`
        - `1` -> `(ScalingActionKind.SCALE_OUT, 'edge-x86', 1)`
        - `2` -> `(ScalingActionKind.SCALE_IN,  'edge-x86', 1)`
        - ...
    Con `max_scale_step > 1`, per ogni ring vengono aggiunti i passi `1..K`:
        `(SCALE_OUT, ring, 1), (SCALE_IN, ring, 1), (SCALE_OUT, ring, 2), (SCALE_IN, ring, 2), ...`
    """

    def __init__(self, ring_ids: tuple[str, ...], *, max_scale_step: int = 1) -> None:
        if max_scale_step < 1:
            raise ValueError('max_scale_step deve essere >= 1')

        self._ring_ids = tuple(ring_ids)
        self._max_scale_step = int(max_scale_step)

        actions: list[tuple[ScalingActionKind, str | None, int]] = [(ScalingActionKind.HOLD, None, 1)]
        for ring_id in self._ring_ids:
            for step in range(1, self._max_scale_step + 1):
                actions.append((ScalingActionKind.SCALE_OUT, ring_id, step))
                actions.append((ScalingActionKind.SCALE_IN, ring_id, step))

        # Tupla immutabile di lunghezza 1 + 2*R*K.
        self._action_space: tuple[tuple[ScalingActionKind, str | None, int], ...] = tuple(actions)

        # Mappa inversa (ScalingActionKind, ring_id | None, count) -> indice discreto.
        self._index = {triple: idx for idx, triple in enumerate(self._action_space)}

    ### Properties ###

    @property
    def ring_ids(self) -> tuple[str, ...]:
        """Elenco ordinato degli identificativi dei ring codificati."""
        return self._ring_ids

    @property
    def max_scale_step(self) -> int:
        """Numero massimo di nodi scalabili in un singolo passo decisionale."""
        return self._max_scale_step

    @property
    def action_dim(self) -> int:
        """Dimensione totale dello spazio discreto delle azioni."""
        return len(self._action_space)

    ### Encoding and decoding ###

    def decode(self, action_index: int) -> tuple[ScalingActionKind, str | None]:
        """Decodifica un indice discreto in (ScalingActionKind, ring_id | None)."""
        kind, ring_id, _ = self._action_space[action_index]
        return kind, ring_id

    def decode_with_count(self, action_index: int) -> tuple[ScalingActionKind, str | None, int]:
        """Decodifica un indice discreto in (ScalingActionKind, ring_id | None, count)."""
        return self._action_space[action_index]

    def encode(self, kind: ScalingActionKind, ring_id: str | None = None, count: int = 1) -> int:
        """Codifica (ScalingActionKind, ring_id, count) nel suo indice discreto."""
        if kind is ScalingActionKind.HOLD:
            return 0
        return self._index[(kind, ring_id, int(count))]

    ### Action masking ###

    def action_mask(self, observation: ZoneObservation) -> np.ndarray:
        """Costruisce la maschera booleana delle azioni ammissibili dall'osservazione di zona."""
        by_id: dict[str, RingObservation] = {ring.ring_id: ring for ring in observation.rings}

        mask = np.zeros(len(self._action_space), dtype=bool)
        mask[0] = True  # HOLD resta sempre disponibile.

        for idx, (kind, ring_id, step) in enumerate(self._action_space[1:], start=1):
            ring = by_id.get(ring_id) if ring_id is not None else None
            if ring is None:
                continue

            if kind is ScalingActionKind.SCALE_OUT:
                mask[idx] = ring.can_scale_out and ring.remaining_quota >= step
            elif kind is ScalingActionKind.SCALE_IN:
                mask[idx] = ring.can_scale_in and (ring.ready_nodes - ring.min_nodes) >= step

        return mask
