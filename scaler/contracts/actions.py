"""Comandi di scaling ed esiti di attuazione (mappabili 1-a-1 su Protobuf/gRPC)."""

from dataclasses import dataclass
from enum import StrEnum


####################
### Action enums ###
####################

class ScalingActionKind(StrEnum):
    """Tipo di operazione di scaling decidibile dallo Zone Controller."""

    HOLD = 'hold'            # Mantieni: non avvia nuove operazioni; quelle in corso proseguono.
    SCALE_OUT = 'scale_out'  # Avvia: acquisisce e registra un nuovo nodo nel pool/ring.
    SCALE_IN = 'scale_in'    # Consolida: seleziona un nodo, lo esclude dal routing e ne attende il drain.


class CommandOutcome(StrEnum):
    """Esito della richiesta di scaling gestita dall'Infra Controller."""

    ACCEPTED = 'accepted'        # Comando accettato e preso in carico dall'Infra Controller.
    REJECTED = 'rejected'        # Comando rifiutato per vincoli di capacità, stato o validazione.
    IN_PROGRESS = 'in_progress'  # Operazione di scaling attualmente in corso (boot o drain).
    COMPLETED = 'completed'      # Operazione conclusa con successo.
    FAILED = 'failed'            # Operazione fallita durante l'attuazione.


############################
### Commands and results ###
############################

@dataclass(frozen=True)
class ScalingCommand:
    """Comando di scaling emesso dallo Zone Controller verso l'Infra Controller."""

    command_id: str
    decision_id: int
    ring_id: str | None
    action: ScalingActionKind
    state_version: int
    issued_at_s: float
    count: int = 1


@dataclass(frozen=True)
class ScalingResult:
    """Ricevuta o esito dell'attuazione di un comando di scaling."""

    command: ScalingCommand
    outcome: CommandOutcome
    reason: str | None = None
    node_name: str | None = None
    completed_at_s: float | None = None
