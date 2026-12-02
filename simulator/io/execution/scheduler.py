"""Configurazione dello scheduler locale condivisa dai nodi.

Esempio TOML nello scenario (tutti i parametri sono opzionali):

    [scheduler]
    policy = "default"               # opzionale (default: "default" | "edgeonly" | "edgecloud" | "cloudonly")
    fallback_local = false           # opzionale (default: false)
    offloading_cache_validity_s = 60 # opzionale (default: 60.0)

    [scheduler.queue]
    capacity = 0                     # opzionale (default: 0, coda disabilitata)
"""

from dataclasses import dataclass

from simulator.model.scheduling.offloading import SchedulingPolicy
from simulator.utils.validation import (
    boolean,
    enum_value,
    nonnegative_integer,
    nonnegative_number,
    validate_mapping,
)

# Campi opzionali ammessi nella sezione [scheduler] e nella sottosezione [scheduler.queue].
_OPTIONAL_FIELDS = ('queue', 'policy', 'fallback_local', 'offloading_cache_validity_s')
_QUEUE_OPTIONAL_FIELDS = ('capacity',)


###############################
### Scheduler configuration ###
###############################

@dataclass(frozen=True)
class _SchedulerConfig:
    """Parametri della politica di ammissione locale, condivisi dai nodi."""

    queue_capacity: int
    policy: SchedulingPolicy
    fallback_local: bool
    offloading_cache_validity_s: float = 60.0

    ### Parsing ###

    @classmethod
    def parse(cls, scheduler: object) -> '_SchedulerConfig':
        """Parse e validazione della configurazione dello scheduler."""
        # Normalizza la sezione assente in tabella vuota per applicare i default.
        raw = {} if scheduler is None else validate_mapping(scheduler, 'scheduler', optional=_OPTIONAL_FIELDS)

        # Estrae la capacità della coda e i parametri della politica di scheduling.
        capacity = cls._parse_queue_capacity(raw.get('queue', {}))
        policy = enum_value(raw.get('policy', SchedulingPolicy.DEFAULT), SchedulingPolicy, 'scheduler.policy')
        fallback = boolean(raw.get('fallback_local', False), 'scheduler.fallback_local')
        cache_validity = nonnegative_number(
            raw.get('offloading_cache_validity_s', 60.0), 'scheduler.offloading_cache_validity_s',
        )

        return cls(
            queue_capacity=capacity,
            policy=policy,
            fallback_local=fallback,
            offloading_cache_validity_s=cache_validity,
        )

    ### Validation helpers ###

    @staticmethod
    def _parse_queue_capacity(queue: object) -> int:
        """Valida la sottosezione [scheduler.queue] e restituisce la capacità della coda."""
        table = validate_mapping(queue, 'scheduler.queue', optional=_QUEUE_OPTIONAL_FIELDS)
        return nonnegative_integer(table.get('capacity', 0), 'scheduler.queue.capacity')
