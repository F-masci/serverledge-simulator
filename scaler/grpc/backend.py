"""Implementazione gRPC di `ScalingBackend` verso gli Infra Controller Go."""

import logging
import time
from collections.abc import Mapping
from types import TracebackType

import grpc

from ..contracts import (
    CommandOutcome,
    ScalingActionKind,
    ScalingBackend,
    ScalingCommand,
    ScalingResult,
    ZoneObservation,
)
from .mappers import (
    command_to_proto,
    result_from_proto,
    ring_observation_from_proto,
)
from .v1 import scaling_pb2, scaling_pb2_grpc

logger = logging.getLogger(__name__)

# Codici di errore gRPC transitori per cui è lecito tentare riconciliazione e retry.
_RETRYABLE_STATUS_CODES = frozenset({
    grpc.StatusCode.DEADLINE_EXCEEDED,
    grpc.StatusCode.UNAVAILABLE,
})

# Esiti positivi di un singolo sotto-comando durante l'esecuzione multi-nodo.
_ACCEPTED_OUTCOMES = frozenset({
    CommandOutcome.ACCEPTED,
    CommandOutcome.IN_PROGRESS,
    CommandOutcome.COMPLETED,
})


############################
### gRPC scaling backend ###
############################

class GrpcScalingBackend(ScalingBackend):
    """Client gRPC che collega `ZoneController` agli Infra Controller Go di una zona.

    Ogni ring della zona corrisponde a un canale gRPC verso il rispettivo
    `InfraControllerService`. `observe()` interroga tutti i ring in ordine
    deterministico e aggrega una `ZoneObservation`; `execute()` instrada il
    comando al ring destinatario riconciliando tramite `GetCommandStatus`
    in caso di timeout o indisponibilità transitoria.
    """

    def __init__(
        self,
        *,
        region_id: str,
        ring_endpoints: Mapping[str, str],
        rpc_timeout_s: float = 5.0,
        command_deadline_s: float = 0.0,
        rejection_timeout_s: float = 10.0,
        reset_interval_on_observe: bool = True,
        max_execute_retries: int = 1,
    ) -> None:
        if not region_id:
            raise ValueError('region_id non può essere vuoto')
        if not ring_endpoints:
            raise ValueError('ring_endpoints deve contenere almeno un ring')
        if rpc_timeout_s <= 0.0:
            raise ValueError('rpc_timeout_s deve essere > 0')
        if command_deadline_s < 0.0:
            raise ValueError('command_deadline_s deve essere >= 0')
        if rejection_timeout_s < 0.0:
            raise ValueError('rejection_timeout_s deve essere >= 0')
        if max_execute_retries < 0:
            raise ValueError('max_execute_retries deve essere >= 0')

        self._region_id = region_id
        # Mantiene l'ordine deterministico dei ring (chiave di coerenza con ActionCodec/Encoder).
        self._ring_ids = tuple(ring_endpoints.keys())
        self._rpc_timeout_s = float(rpc_timeout_s)
        self._command_deadline_s = float(command_deadline_s)
        self._rejection_timeout_s = float(rejection_timeout_s)
        self._reset_interval_on_observe = bool(reset_interval_on_observe)
        self._max_execute_retries = int(max_execute_retries)

        # Crea un canale gRPC e uno stub tipizzato per ciascun Infra Controller.
        self._channels: dict[str, grpc.Channel] = {}
        self._stubs: dict[str, scaling_pb2_grpc.InfraControllerServiceStub] = {}
        for ring_id in self._ring_ids:
            target = ring_endpoints[ring_id]
            channel = grpc.insecure_channel(target)
            self._channels[ring_id] = channel
            self._stubs[ring_id] = scaling_pb2_grpc.InfraControllerServiceStub(channel)

    ### Properties ###

    @property
    def region_id(self) -> str:
        """Identificativo della regione/zona gestita."""
        return self._region_id

    @property
    def ring_ids(self) -> tuple[str, ...]:
        """Elenco ordinato e deterministico degli ID dei ring della zona."""
        return self._ring_ids

    ### Lifecycle ###

    def close(self) -> None:
        """Chiude tutti i canali gRPC aperti verso gli Infra Controller."""
        for channel in self._channels.values():
            channel.close()

    def __enter__(self) -> 'GrpcScalingBackend':
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    ### Operations ###

    def observe(self) -> ZoneObservation:
        """Raccoglie le `RingObservation` da tutti gli Infra Controller e costruisce `ZoneObservation`."""
        ring_obs = []
        total_energy_kwh = 0.0
        total_alloc_cost = 0.0
        total_wait_req_s = 0.0
        total_rejections = 0
        state_version_sum = 0
        latest_timestamp_s = 0.0

        # Interroga ogni ring nell'ordine canonico e aggrega costi, attese e rifiuti della zona.
        for ring_id in self._ring_ids:
            stub = self._stubs[ring_id]
            req = scaling_pb2.ObserveRingRequest(
                ring_id=ring_id,
                reset_interval=self._reset_interval_on_observe,
            )
            msg = stub.ObserveRing(req, timeout=self._rpc_timeout_s)
            ring_obs.append(ring_observation_from_proto(msg))

            total_energy_kwh += float(msg.interval_energy_kwh)
            total_alloc_cost += float(msg.interval_allocation_cost)
            total_wait_req_s += float(msg.interval_delay_req_s)
            total_rejections += int(msg.interval_rejections)
            state_version_sum += int(msg.state_version)
            if float(msg.timestamp_s) > latest_timestamp_s:
                latest_timestamp_s = float(msg.timestamp_s)

        # Fallback sul clock locale se nessun Infra Controller ha valorizzato timestamp_s.
        if latest_timestamp_s <= 0.0:
            latest_timestamp_s = time.time()

        return ZoneObservation(
            region_id=self._region_id,
            timestamp_s=latest_timestamp_s,
            state_version=state_version_sum,
            rings=tuple(ring_obs),
            interval_energy_kwh=total_energy_kwh,
            interval_allocation_cost=total_alloc_cost,
            interval_wait_req_s=total_wait_req_s,
            interval_rejection_penalty_req_s=total_rejections * self._rejection_timeout_s,
        )

    def execute(self, command: ScalingCommand) -> ScalingResult:
        """Invia il comando di scaling all'Infra Controller del ring destinatario.

        Per `HOLD` restituisce subito `COMPLETED` senza chiamate di rete.
        In caso di timeout o errore transitorio (`DEADLINE_EXCEEDED` / `UNAVAILABLE`),
        riconcilia prima con `GetCommandStatus(command_id)` e riprova solo se il
        comando non risulta già registrato sull'Infra Controller.
        """
        # HOLD non richiede alcuna chiamata RPC verso gli Infra Controller.
        if command.action == ScalingActionKind.HOLD or command.ring_id is None:
            return ScalingResult(
                command=command,
                outcome=CommandOutcome.COMPLETED,
                completed_at_s=time.time(),
            )

        stub = self._stubs.get(command.ring_id)
        if stub is None:
            return ScalingResult(
                command=command,
                outcome=CommandOutcome.REJECTED,
                reason=f'ring_id sconosciuto: {command.ring_id}',
                completed_at_s=time.time(),
            )

        requested = max(1, int(command.count))
        if requested == 1:
            return self._execute_single(stub, command)

        return self._execute_batch(stub, command, requested)

    def get_command_status(self, ring_id: str, command_id: str) -> ScalingResult | None:
        """Interroga `GetCommandStatus` su un ring; restituisce `None` se il comando non è noto o irraggiungibile."""
        stub = self._stubs.get(ring_id)
        if stub is None:
            return None

        try:
            resp = stub.GetCommandStatus(
                scaling_pb2.GetCommandStatusRequest(command_id=command_id),
                timeout=self._rpc_timeout_s,
            )
            return result_from_proto(resp)
        except grpc.RpcError as exc:
            if exc.code() == grpc.StatusCode.NOT_FOUND:
                return None
            logger.debug(
                'GetCommandStatus non riuscito (ring=%s, cmd=%s): %s',
                ring_id,
                command_id,
                exc.code().name,
            )
            return None

    ### Execution helpers ###

    def _execute_batch(
        self,
        stub: scaling_pb2_grpc.InfraControllerServiceStub,
        command: ScalingCommand,
        requested: int,
    ) -> ScalingResult:
        """Scompone un comando multi-nodo in `requested` sotto-comandi sequenziali da 1 nodo."""
        node_names: list[str] = []
        last_result: ScalingResult | None = None

        for idx in range(requested):
            sub_cmd = ScalingCommand(
                command_id=f'{command.command_id}-{idx + 1}',
                decision_id=command.decision_id,
                ring_id=command.ring_id,
                action=command.action,
                state_version=command.state_version + idx,
                issued_at_s=command.issued_at_s,
                count=1,
            )
            res = self._execute_single(stub, sub_cmd)
            last_result = res
            if res.outcome in _ACCEPTED_OUTCOMES:
                if res.node_name:
                    node_names.append(res.node_name)
            else:
                break

        # Se almeno un nodo è stato avviato/drenato, segnala l'operazione complessiva in corso.
        if node_names:
            return ScalingResult(
                command=command,
                outcome=CommandOutcome.IN_PROGRESS,
                node_name=','.join(node_names),
                completed_at_s=None,
            )

        return ScalingResult(
            command=command,
            outcome=last_result.outcome if last_result is not None else CommandOutcome.FAILED,
            reason=last_result.reason if last_result is not None else 'gRPC batch execute failed',
            completed_at_s=last_result.completed_at_s if last_result is not None else time.time(),
        )

    def _execute_single(
        self,
        stub: scaling_pb2_grpc.InfraControllerServiceStub,
        command: ScalingCommand,
    ) -> ScalingResult:
        """Invia un singolo comando gRPC con retry e riconciliazione idempotente."""
        deadline_s = time.time() + self._command_deadline_s if self._command_deadline_s > 0.0 else 0.0
        proto_cmd = command_to_proto(command, deadline_s=deadline_s)

        last_error: str | None = None
        for attempt in range(self._max_execute_retries + 1):
            try:
                resp = stub.ExecuteScalingCommand(proto_cmd, timeout=self._rpc_timeout_s)
                return result_from_proto(resp)
            except grpc.RpcError as exc:
                code = exc.code()
                last_error = f'gRPC {code.name}: {exc.details()}'
                logger.warning(
                    'ExecuteScalingCommand fallito (ring=%s, cmd=%s, attempt=%d): %s',
                    command.ring_id,
                    command.command_id,
                    attempt + 1,
                    last_error,
                )

                if code not in _RETRYABLE_STATUS_CODES:
                    break

                # Prima di un eventuale retry, riconcilia lo stesso command_id per evitare doppi avvii.
                reconciled = self.get_command_status(command.ring_id, command.command_id)
                if reconciled is not None:
                    logger.info(
                        'Comando %s riconciliato su ring=%s con esito=%s',
                        command.command_id,
                        command.ring_id,
                        reconciled.outcome.value,
                    )
                    return reconciled

        return ScalingResult(
            command=command,
            outcome=CommandOutcome.FAILED,
            reason=last_error or 'gRPC execute failed',
            completed_at_s=time.time(),
        )
