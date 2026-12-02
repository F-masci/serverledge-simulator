"""Eventi del ciclo di vita delle richieste: arrivi, consegne, completamenti e risposte."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..execution.function import Function
from ..execution.request import Request
from .event import Event

if TYPE_CHECKING:
    from simulator.bindings import RequestBindings

    from ..topology.node import Node
    from ..topology.region import Region


################################
### Request lifecycle events ###
################################

@dataclass(frozen=True)
class ArrivalEvent(Event):
    """Evento di arrivo esterno di una nuova invocazione."""

    function: Function
    entry_region: Region
    entry_node: Node | None
    request_bindings: RequestBindings | None = None

    def execute(self) -> None:
        """Pianifica il prossimo arrivo e invia la richiesta alla regione di ingresso."""
        now = self.ctx.now
        sampler = self.function.sampler
        if sampler is None:
            raise RuntimeError("La funzione dell'arrivo deve avere un campionatore")

        # TODO: campionare servizio e cold start dopo il placement, da profili
        # calibrati per funzione e destinazione (architettura, capacità e carico).
        # Calibrare anche la latenza di offloading per tratta con misure del reale.
        service_duration = sampler.service.sample()
        can_offload = self.ctx.scenario.invocation.can_offload

        # Crea la richiesta con i parametri campionati e applica subito i suoi binding.
        request = Request(
            self.function,
            service_duration=service_duration,
            arrival_time=now,
            can_offload=can_offload,
        )
        if self.request_bindings is not None:
            self.request_bindings.bind(request)

        # Notifica l'arrivo della richiesta per la funzione nella regione di ingresso.
        self.ctx.observer.notify_arrival(request, region=self.entry_region)

        # Pianifica il prossimo arrivo secondo l'interarrivo campionato.
        next_time = now + sampler.arrivals.next_iat(now)
        if next_time <= now:
            raise ValueError('Interarrivo troppo piccolo per avanzare il tempo simulato')
        self.ctx.engine.schedule(next_time, self)

        # Inoltra la richiesta nella regione di ingresso.
        self.entry_region.submit(request, now=now, node=self.entry_node)


@dataclass(frozen=True)
class RegionDeliveryEvent(Event):
    """Evento di consegna di una richiesta inoltrata a una regione remota."""

    request: Request
    region: Region
    node: Node | None = None

    def execute(self) -> None:
        """Inoltra la richiesta alla regione di destinazione."""
        now = self.ctx.now

        # Notifica l'osservatore della consegna della richiesta alla regione di destinazione.
        self.ctx.observer.notify_request_delivered(self.request)

        # Inoltra la richiesta alla regione di destinazione (le callback sono già legate alla richiesta).
        self.region.submit(self.request, now=now, node=self.node)


@dataclass(frozen=True)
class CompletionEvent(Event):
    """Evento di fine servizio di una richiesta accettata."""

    request: Request

    def execute(self) -> None:
        """Termina il servizio e pianifica l'eventuale ritorno della risposta."""
        now = self.ctx.now
        request = self.request
        if not request.is_accepted:
            raise ValueError('Solo una richiesta accettata può essere completata')

        # Se la richiesta prevede un ritardo di ritorno, pianifica l'evento di risposta.
        if request.return_delay > 0:
            request.begin_response(now)
            response_event = ResponseEvent(ctx=self.ctx, request=request)
            self.ctx.engine.schedule_after(request.return_delay, response_event)
            return

        # Senza ritardo di ritorno completa subito la richiesta; on_completed notifica l'osservatore.
        request.complete(now)


@dataclass(frozen=True)
class ResponseEvent(Event):
    """Evento di consegna al client della risposta (o del rifiuto) da una regione remota."""

    request: Request

    def execute(self) -> None:
        """Completa la risposta o il rifiuto della richiesta."""
        request = self.request
        if not request.is_responding:
            raise ValueError('La richiesta non ha una risposta in transito')

        # Distingue un rifiuto remoto in transito da un completamento ordinario.
        if request.rejection_reason is not None:
            request.finish_rejection()
            return

        # Completa la risposta della richiesta; on_completed notifica l'osservatore.
        request.finish_response()
