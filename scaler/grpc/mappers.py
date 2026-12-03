"""Conversioni tra i DTO di `scaler.contracts` e i messaggi Protobuf `infrascaler.v1`."""

from ..contracts import (
    CommandOutcome,
    RingObservation,
    ScalingActionKind,
    ScalingCommand,
    ScalingResult,
)
from .v1 import scaling_pb2

# Mappe di traduzione tra enum di dominio e costanti Protobuf infrascaler.v1.
_ACTION_TO_PROTO = {
    ScalingActionKind.HOLD: scaling_pb2.SCALING_ACTION_KIND_HOLD,
    ScalingActionKind.SCALE_OUT: scaling_pb2.SCALING_ACTION_KIND_SCALE_OUT,
    ScalingActionKind.SCALE_IN: scaling_pb2.SCALING_ACTION_KIND_SCALE_IN,
}
_PROTO_TO_ACTION = {proto_val: kind for kind, proto_val in _ACTION_TO_PROTO.items()}

_PROTO_TO_OUTCOME = {
    scaling_pb2.COMMAND_OUTCOME_ACCEPTED: CommandOutcome.ACCEPTED,
    scaling_pb2.COMMAND_OUTCOME_REJECTED: CommandOutcome.REJECTED,
    scaling_pb2.COMMAND_OUTCOME_IN_PROGRESS: CommandOutcome.IN_PROGRESS,
    scaling_pb2.COMMAND_OUTCOME_COMPLETED: CommandOutcome.COMPLETED,
    scaling_pb2.COMMAND_OUTCOME_FAILED: CommandOutcome.FAILED,
}


###########################
### Protobuf converters ###
###########################

def ring_observation_from_proto(msg: scaling_pb2.RingObservation) -> RingObservation:
    """Converte la risposta Protobuf `ObserveRing` nel DTO `RingObservation`."""
    return RingObservation(
        ring_id=msg.ring_id,
        recent_arrivals=int(msg.recent_arrivals),
        backlog_count=int(msg.backlog_count),
        backlog_max_age_s=float(msg.backlog_max_age_s),
        cpu_utilization=float(msg.cpu_utilization),
        memory_utilization=float(msg.memory_utilization),
        ready_nodes=int(msg.ready_nodes),
        provisioning_nodes=int(msg.provisioning_nodes),
        draining_nodes=int(msg.draining_nodes),
        est_remaining_boot_s=float(msg.est_remaining_boot_s),
        remaining_quota=int(msg.remaining_quota),
        min_nodes=int(msg.min_nodes),
        max_nodes=int(msg.max_nodes),
        boot_time_s=float(msg.boot_time_s),
        interval_energy_kwh=float(msg.interval_energy_kwh),
        interval_delay_req_s=float(msg.interval_delay_req_s),
        interval_rejections=int(msg.interval_rejections),
        can_scale_out=bool(msg.can_scale_out),
        can_scale_in=bool(msg.can_scale_in),
    )


def command_to_proto(command: ScalingCommand, *, deadline_s: float = 0.0) -> scaling_pb2.ScalingCommand:
    """Serializza `ScalingCommand` nel messaggio Protobuf per `ExecuteScalingCommand`."""
    return scaling_pb2.ScalingCommand(
        command_id=command.command_id,
        decision_id=command.decision_id,
        ring_id=command.ring_id or '',
        action=_ACTION_TO_PROTO[command.action],
        state_version=command.state_version,
        issued_at_s=command.issued_at_s,
        deadline_s=deadline_s,
    )


def result_from_proto(msg: scaling_pb2.ScalingResult) -> ScalingResult:
    """Converte la risposta Protobuf `ExecuteScalingCommand`/`GetCommandStatus` in `ScalingResult`."""
    # Verifica che azione ed esito ricevuti dal server siano mappati nel contratto locale.
    if msg.command.action not in _PROTO_TO_ACTION:
        raise ValueError(f'Unsupported ScalingActionKind proto value: {msg.command.action}')
    if msg.outcome not in _PROTO_TO_OUTCOME:
        raise ValueError(f'Unsupported CommandOutcome proto value: {msg.outcome}')

    return ScalingResult(
        command=ScalingCommand(
            command_id=msg.command.command_id,
            decision_id=int(msg.command.decision_id),
            ring_id=msg.command.ring_id or None,
            action=_PROTO_TO_ACTION[msg.command.action],
            state_version=int(msg.command.state_version),
            issued_at_s=float(msg.command.issued_at_s),
        ),
        outcome=_PROTO_TO_OUTCOME[msg.outcome],
        reason=msg.reason if msg.HasField('reason') else None,
        node_name=msg.node_name if msg.HasField('node_name') else None,
        completed_at_s=float(msg.completed_at_s) if msg.HasField('completed_at_s') else None,
    )
