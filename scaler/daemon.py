"""Daemon periodico dello Zone Controller collegato a un `ScalingBackend`."""

import json
import logging
import threading
import time
from pathlib import Path

from .contracts import (
    CommandOutcome,
    ScalingActionKind,
    ScalingBackend,
    ScalingCommand,
    ScalingResult,
    ZoneObservation,
)
from .core import RewardBreakdown, ZoneController

logger = logging.getLogger(__name__)

# Esiti che contano come accettazione del comando di scaling lato attuatore.
_ACCEPTED_OUTCOMES = frozenset({
    CommandOutcome.ACCEPTED,
    CommandOutcome.IN_PROGRESS,
    CommandOutcome.COMPLETED,
})


##############################
### Zone controller daemon ###
##############################

class ZoneControllerDaemon:
    """Esegue il ciclo periodico di controllo `ZoneController.control_step(backend)` ogni Delta."""

    def __init__(
        self,
        *,
        controller: ZoneController,
        backend: ScalingBackend,
        interval_s: float,
        policy_name: str = 'custom',
        metrics_output: str | Path | None = None,
    ) -> None:
        if interval_s <= 0.0:
            raise ValueError('interval_s deve essere > 0')

        self._controller = controller
        self._backend = backend
        self._interval_s = float(interval_s)
        self._policy_name = policy_name
        self._metrics_output = Path(metrics_output) if metrics_output is not None else None
        self._stop_event = threading.Event()

        # Accumulatori delle metriche dello scaler reale (struttura compatibile con `Scaler.metrics_snapshot()`).
        self._decisions = 0
        self._hold_count = 0
        self._scale_out_requested = 0
        self._scale_out_accepted = 0
        self._scale_out_rejected = 0
        self._scale_in_requested = 0
        self._scale_in_accepted = 0
        self._scale_in_rejected = 0
        self._total_energy_kwh = 0.0
        self._total_allocation_cost = 0.0
        self._total_k_cost = 0.0
        self._total_d_cost_req_s = 0.0
        self._total_reward = 0.0
        self._last_rings: dict[str, dict[str, object]] = {}
        self._steps_log: list[dict[str, object]] = []

    ### Lifecycle ###

    def stop(self) -> None:
        """Richiede l'arresto pulito del loop periodico."""
        self._stop_event.set()

    ### Metrics ###

    def metrics_snapshot(self) -> dict[str, object]:
        """Esporta le metriche aggregate dello scaler reale in formato compatibile col simulatore."""
        return {
            'mode': self._policy_name,
            'region': self._backend.region_id,
            'interval_s': self._interval_s,
            'decisions': self._decisions,
            'costs': {
                'total_energy_kwh': self._total_energy_kwh,
                'total_allocation_cost': self._total_allocation_cost,
                'total_k_cost': self._total_k_cost,
                'total_d_cost_req_s': self._total_d_cost_req_s,
                'total_reward': self._total_reward,
            },
            'actuator': {
                'hold_count': self._hold_count,
                'scale_out_requested': self._scale_out_requested,
                'scale_out_completed': self._scale_out_accepted,
                'scale_out_failed': self._scale_out_rejected,
                'scale_in_requested': self._scale_in_requested,
                'scale_in_completed': self._scale_in_accepted,
                'scale_in_failed': self._scale_in_rejected,
                'rings': dict(self._last_rings),
            },
            'steps': list(self._steps_log),
        }

    def save_metrics(self) -> None:
        """Scrive lo snapshot JSON delle metriche su disco se `metrics_output` è configurato."""
        if self._metrics_output is None:
            return

        # Scrittura atomica tramite file temporaneo per evitare letture parziali.
        self._metrics_output.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._metrics_output.with_suffix(self._metrics_output.suffix + '.tmp')
        tmp.write_text(json.dumps(self.metrics_snapshot(), indent=2), encoding='utf-8')
        tmp.replace(self._metrics_output)

    ### Control loop ###

    def run_once(
        self,
        *,
        deterministic: bool = True,
    ) -> tuple[ZoneObservation, ScalingCommand, ScalingResult, RewardBreakdown]:
        """Esegue un singolo passo di controllo e registra esito e metriche nei log."""
        obs, cmd, result, breakdown = self._controller.control_step(
            self._backend,
            deterministic=deterministic,
        )
        self._record_step(obs, cmd, result, breakdown)
        self.save_metrics()

        logger.info(
            '[ZoneController][%s] decision=%d action=%s ring=%s outcome=%s node=%s '
            'reward=%.4f k_cost=%.6f d_cost=%.3f',
            obs.region_id,
            cmd.decision_id,
            cmd.action.value,
            cmd.ring_id or '-',
            result.outcome.value,
            result.node_name or '-',
            breakdown.reward,
            breakdown.k_cost,
            breakdown.d_cost_req_s,
        )
        return obs, cmd, result, breakdown

    def run_forever(
        self,
        *,
        max_steps: int | None = None,
        deterministic: bool = True,
        wait_first: bool = True,
    ) -> int:
        """Avvia il ciclo periodico ogni `interval_s` secondi fino a `stop()` o `max_steps`.

        Quando `wait_first=True` (default, coerente con il simulatore), azzera la finestra
        iniziale a t=0 con una `observe()` di warmup ed esegue la prima decisione a t=Delta.
        Restituisce il numero di passi completati.
        """
        if wait_first:
            try:
                # Azzera i contatori pre-replay (es. idle durante il startup del lab) prima del primo Delta.
                self._backend.observe()
            except Exception:
                logger.debug('[ZoneController] Observe iniziale di reset non riuscita', exc_info=True)
            self._stop_event.wait(timeout=self._interval_s)

        steps = 0
        while not self._stop_event.is_set():
            step_start = time.monotonic()
            try:
                self.run_once(deterministic=deterministic)
            except Exception:
                # Non arresta il daemon su un errore transitorio di rete: riprova al prossimo Delta.
                logger.exception('[ZoneController] Errore durante il passo decisionale %d', steps + 1)

            steps += 1
            if max_steps is not None and steps >= max_steps:
                break

            elapsed = time.monotonic() - step_start
            remaining = max(0.0, self._interval_s - elapsed)
            if remaining > 0.0:
                self._stop_event.wait(timeout=remaining)

        return steps

    ### Helpers ###

    def _record_step(
        self,
        obs: ZoneObservation,
        cmd: ScalingCommand,
        result: ScalingResult,
        breakdown: RewardBreakdown,
    ) -> None:
        """Aggiorna gli accumulatori interni con l'esito del passo decisionale corrente."""
        self._decisions += 1
        self._total_energy_kwh += obs.interval_energy_kwh
        self._total_allocation_cost += obs.interval_allocation_cost
        self._total_k_cost += breakdown.k_cost
        self._total_d_cost_req_s += breakdown.d_cost_req_s
        self._total_reward += breakdown.reward

        # Contabilizza i nodi richiesti, accettati e rifiutati per azione.
        requested = max(1, int(cmd.count))
        accepted_nodes = (
            len([name for name in result.node_name.split(',') if name])
            if result.outcome in _ACCEPTED_OUTCOMES and result.node_name
            else (requested if result.outcome in _ACCEPTED_OUTCOMES else 0)
        )
        if cmd.action == ScalingActionKind.HOLD:
            self._hold_count += 1
        elif cmd.action == ScalingActionKind.SCALE_OUT:
            self._scale_out_requested += requested
            self._scale_out_accepted += accepted_nodes
            self._scale_out_rejected += max(0, requested - accepted_nodes)
        elif cmd.action == ScalingActionKind.SCALE_IN:
            self._scale_in_requested += requested
            self._scale_in_accepted += accepted_nodes
            self._scale_in_rejected += max(0, requested - accepted_nodes)

        # Aggiorna l'ultima fotografia di capacità per ciascun ring.
        for ring in obs.rings:
            self._last_rings[ring.ring_id] = {
                'ready_nodes': ring.ready_nodes,
                'provisioning_nodes': ring.provisioning_nodes,
                'draining_nodes': ring.draining_nodes,
                'min_nodes': ring.min_nodes,
                'max_nodes': ring.max_nodes,
                'remaining_quota': ring.remaining_quota,
            }

        self._steps_log.append({
            'decision_id': cmd.decision_id,
            'timestamp_s': obs.timestamp_s,
            'action': cmd.action.value,
            'ring_id': cmd.ring_id,
            'outcome': result.outcome.value,
            'node_name': result.node_name,
            'reward': breakdown.reward,
            'k_cost': breakdown.k_cost,
            'd_cost_req_s': breakdown.d_cost_req_s,
            'energy_kwh': obs.interval_energy_kwh,
        })
