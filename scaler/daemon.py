"""Daemon periodico CLI dello Zone Controller collegato agli Infra Controller Go via gRPC."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import signal
import threading
import time
from collections.abc import Sequence

import numpy as np

from .config import DDQNConfig, PPOConfig, RewardConfig
from .contracts import (
    CommandOutcome,
    FEATURES_PER_RING,
    ScalingActionKind,
    ScalingBackend,
    ScalingCommand,
    ScalingResult,
    ScalingPolicy,
    ZoneObservation,
)
from .core import ActionCodec, RewardBreakdown, ZoneController
from .core.policies import HoldOnlyPolicy, ThresholdBaselinePolicy
from .grpc import GrpcScalingBackend

logger = logging.getLogger(__name__)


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

    def stop(self) -> None:
        """Richiede l'arresto pulito del loop periodico."""
        self._stop_event.set()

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
        self._metrics_output.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._metrics_output.with_suffix(self._metrics_output.suffix + '.tmp')
        tmp.write_text(json.dumps(self.metrics_snapshot(), indent=2), encoding='utf-8')
        tmp.replace(self._metrics_output)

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

        ok_outcomes = {CommandOutcome.ACCEPTED, CommandOutcome.IN_PROGRESS, CommandOutcome.COMPLETED}
        requested = max(1, int(cmd.count))
        accepted_nodes = (
            len([n for n in result.node_name.split(',') if n])
            if result.outcome in ok_outcomes and result.node_name
            else (requested if result.outcome in ok_outcomes else 0)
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

        for r in obs.rings:
            self._last_rings[r.ring_id] = {
                'ready_nodes': r.ready_nodes,
                'provisioning_nodes': r.provisioning_nodes,
                'draining_nodes': r.draining_nodes,
                'min_nodes': r.min_nodes,
                'max_nodes': r.max_nodes,
                'remaining_quota': r.remaining_quota,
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
        """
        Avvia il ciclo periodico ogni `interval_s` secondi fino a `stop()` o `max_steps`.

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


def parse_ring_endpoints(items: Sequence[str]) -> dict[str, str]:
    """Converte una sequenza di coppie `ring_id=host:port` in una mappa ordinata."""
    endpoints: dict[str, str] = {}
    for item in items:
        if '=' not in item:
            raise ValueError(f'Formato --ring non valido (atteso ring_id=host:port): {item!r}')
        ring_id, addr = item.split('=', 1)
        ring_id = ring_id.strip()
        addr = addr.strip()
        if not ring_id or not addr:
            raise ValueError(f'ring_id e indirizzo non possono essere vuoti: {item!r}')
        endpoints[ring_id] = addr
    return endpoints


def build_policy(
    policy_name: str,
    *,
    ring_ids: tuple[str, ...],
    history_length: int,
    max_scale_step: int = 1,
    checkpoint_path: str | None,
    scale_out_threshold: float,
    scale_in_threshold: float,
) -> ScalingPolicy:
    """Istanzia la policy decisionale selezionata da CLI (`hold`, `threshold` o `ppo`)."""
    name = policy_name.strip().lower()
    if name == 'hold':
        return HoldOnlyPolicy()
    if name == 'threshold':
        return ThresholdBaselinePolicy(
            ring_ids,
            scale_out_threshold=scale_out_threshold,
            scale_in_threshold=scale_in_threshold,
            max_scale_step=max_scale_step,
        )
    if name == 'ppo':
        if not checkpoint_path:
            raise ValueError('--checkpoint è obbligatorio con --policy ppo')
        from .rllib import RLlibPPOPolicy

        obs_dim = len(ring_ids) * FEATURES_PER_RING * history_length
        action_dim = 1 + 2 * len(ring_ids) * max_scale_step
        return RLlibPPOPolicy(
            obs_dim=obs_dim,
            action_dim=action_dim,
            config=PPOConfig(checkpoint_path=checkpoint_path, deterministic=True),
        )
    if name == 'ddqn':
        if not checkpoint_path:
            raise ValueError('--checkpoint è obbligatorio con --policy ddqn')
        from .rllib import RLlibDDQNPolicy

        obs_dim = len(ring_ids) * FEATURES_PER_RING * history_length
        action_dim = 1 + 2 * len(ring_ids) * max_scale_step
        return RLlibDDQNPolicy(
            obs_dim=obs_dim,
            action_dim=action_dim,
            config=DDQNConfig(checkpoint_path=checkpoint_path, deterministic=True),
        )
    raise ValueError(f'Policy non supportata: {policy_name!r}')


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint CLI: `python -m scaler.daemon --region ROME --ring amd64=127.0.0.1:50051`."""
    parser = argparse.ArgumentParser(
        description='Avvia lo Zone Controller Python collegato agli Infra Controller Go via gRPC.',
    )
    parser.add_argument('--region', default='ROME', help='Identificativo della zona/regione')
    parser.add_argument(
        '--ring',
        action='append',
        required=True,
        help='Endpoint Infra Controller nel formato ring_id=host:port (ripetibile per più ring)',
    )
    parser.add_argument('--interval', type=float, default=5.0, help='Intervallo decisionale Delta in secondi')
    parser.add_argument('--history-length', type=int, default=1, help='Lunghezza storico osservazioni dell encoder')
    parser.add_argument('--max-scale-step', type=int, default=1, help='Numero massimo di nodi scalabili per passo (default: 1)')
    parser.add_argument(
        '--policy',
        choices=('hold', 'threshold', 'ppo', 'ddqn'),
        default='threshold',
        help='Policy decisionale da eseguire',
    )
    parser.add_argument('--checkpoint', default=None, help='Percorso checkpoint RLlib (per --policy ppo)')
    parser.add_argument('--scale-out-threshold', type=float, default=0.75, help='Soglia scale-out (policy threshold)')
    parser.add_argument('--scale-in-threshold', type=float, default=0.25, help='Soglia scale-in (policy threshold)')
    parser.add_argument('--rpc-timeout', type=float, default=5.0, help='Timeout RPC gRPC in secondi')
    parser.add_argument('--command-deadline', type=float, default=0.0, help='Scadenza relativa del comando in secondi')
    parser.add_argument('--w-k', type=float, default=1.0, help='Peso del costo infrastrutturale w_K nella reward')
    parser.add_argument('--w-t', type=float, default=1.0, help='Peso del costo QoS w_T nella reward')
    parser.add_argument('--k-ref', type=float, default=0.01, help='Scala di riferimento K_ref per la reward')
    parser.add_argument('--d-ref', type=float, default=10.0, help='Scala di riferimento D_ref per la reward')
    parser.add_argument('--max-steps', type=int, default=None, help='Numero massimo di passi (None = infinito)')
    parser.add_argument('--metrics-output', default=None, help='File JSON su cui salvare le metriche dello scaler')
    parser.add_argument('--log-level', default='INFO', help='Livello di logging (DEBUG, INFO, WARNING, ERROR)')
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format='%(asctime)s %(levelname)s %(message)s',
    )

    ring_endpoints = parse_ring_endpoints(args.ring)
    ring_ids = tuple(ring_endpoints.keys())

    policy = build_policy(
        args.policy,
        ring_ids=ring_ids,
        history_length=args.history_length,
        max_scale_step=args.max_scale_step,
        checkpoint_path=args.checkpoint,
        scale_out_threshold=args.scale_out_threshold,
        scale_in_threshold=args.scale_in_threshold,
    )

    controller = ZoneController(
        region_id=args.region,
        ring_ids=ring_ids,
        policy=policy,
        reward_config=RewardConfig(
            w_k=args.w_k,
            w_t=args.w_t,
            k_ref=args.k_ref,
            d_ref=args.d_ref,
        ),
        interval_s=args.interval,
        history_length=args.history_length,
        max_scale_step=args.max_scale_step,
    )

    with GrpcScalingBackend(
        region_id=args.region,
        ring_endpoints=ring_endpoints,
        rpc_timeout_s=args.rpc_timeout,
        command_deadline_s=args.command_deadline,
    ) as backend:
        daemon = ZoneControllerDaemon(
            controller=controller,
            backend=backend,
            interval_s=args.interval,
            policy_name=args.policy,
            metrics_output=args.metrics_output,
        )

        # Intercetta SIGINT/SIGTERM per chiudere il ciclo e i canali gRPC in modo pulito.
        def _handle_signal(signum: int, _frame: object) -> None:
            logger.info('Ricevuto segnale %d, arresto ZoneControllerDaemon...', signum)
            daemon.stop()

        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

        logger.info(
            'Avvio ZoneControllerDaemon (region=%s, rings=%s, policy=%s, interval=%.2fs)',
            args.region,
            ring_endpoints,
            args.policy,
            args.interval,
        )
        daemon.run_forever(max_steps=args.max_steps, deterministic=True)

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
