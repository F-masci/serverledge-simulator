"""Punto di ingresso CLI dello Zone Controller collegato agli Infra Controller Go via gRPC."""

import argparse
import logging
import signal
from collections.abc import Sequence

from .config import DDQNConfig, PPOConfig, RewardConfig
from .contracts import FEATURES_PER_RING, ScalingPolicy
from .core import ZoneController
from .core.policies import HoldOnlyPolicy, ThresholdBaselinePolicy
from .daemon import ZoneControllerDaemon
from .grpc import GrpcScalingBackend

logger = logging.getLogger(__name__)


###################
### CLI helpers ###
###################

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
    """Istanzia la policy decisionale selezionata da CLI (`hold`, `threshold`, `ppo` o `ddqn`)."""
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

    if name in ('ppo', 'ddqn'):
        if not checkpoint_path:
            raise ValueError(f'--checkpoint è obbligatorio con --policy {name}')

        obs_dim = len(ring_ids) * FEATURES_PER_RING * history_length
        action_dim = 1 + 2 * len(ring_ids) * max_scale_step

        if name == 'ppo':
            from .rllib import RLlibPPOPolicy

            return RLlibPPOPolicy(
                obs_dim=obs_dim,
                action_dim=action_dim,
                config=PPOConfig(checkpoint_path=checkpoint_path, deterministic=True),
            )
        if name == 'ddqn':
            from .rllib import RLlibDDQNPolicy

            return RLlibDDQNPolicy(
                obs_dim=obs_dim,
                action_dim=action_dim,
                config=DDQNConfig(checkpoint_path=checkpoint_path, deterministic=True),
            )

    raise ValueError(f'Policy non supportata: {policy_name!r}')


def _build_arg_parser() -> argparse.ArgumentParser:
    """Costruisce il parser CLI per l'avvio di `ZoneControllerDaemon`."""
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
    parser.add_argument('--history-length', type=int, default=1, help="Lunghezza storico osservazioni dell'encoder")
    parser.add_argument(
        '--max-scale-step',
        type=int,
        default=1,
        help='Numero massimo di nodi scalabili per passo (default: 1)',
    )
    parser.add_argument(
        '--policy',
        choices=('hold', 'threshold', 'ppo', 'ddqn'),
        default='threshold',
        help='Policy decisionale da eseguire',
    )
    parser.add_argument('--checkpoint', default=None, help='Percorso checkpoint RLlib (per --policy ppo/ddqn)')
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
    return parser


######################
### CLI entrypoint ###
######################

def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint CLI: `python -m scaler --region ROME --ring amd64=127.0.0.1:50051`."""
    args = _build_arg_parser().parse_args(argv)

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
