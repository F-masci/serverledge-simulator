"""Parametri di capacità acquisibile, ritardi di transizione e potenza per singolo ring/pool.

Esempio TOML nello scenario (tutti i parametri sono opzionali):

    [regions.edge.infrastructure.rings.scaling]
    min_nodes = 1                # opzionale (default: 0)
    max_nodes = 4                # opzionale (default: max(nodi_iniziali, 1))
    boot_time_s = 5.0            # opzionale (default: 5.0 s)
    shutdown_time_s = 0.0        # opzionale (default: 0.0 s)
    provision_failure_prob = 0.0 # opzionale (default: 0.0, in [0, 1))
    idle_power_w = 50.0          # opzionale (default: 50.0 W)
    max_power_w = 150.0          # opzionale (default: 150.0 W, >= idle_power_w)
    boot_power_w = 80.0          # opzionale (default: idle_power_w)
    drain_power_w = 50.0         # opzionale (default: idle_power_w)
    allocation_cost_per_s = 0.0  # opzionale (default: 0.0)
    cooldown_s = 0.0             # opzionale (default: 0.0 s)
"""

from dataclasses import dataclass

from simulator.utils.validation import (
    nonnegative_integer,
    nonnegative_number,
    optional_value,
    positive_integer,
    probability,
    validate_mapping,
)

# Prefisso canonico e campi opzionali ammessi nella sezione [*.scaling].
_PREFIX = 'ring.scaling'
_OPTIONAL_FIELDS = (
    'min_nodes', 'max_nodes', 'boot_time_s', 'shutdown_time_s',
    'provision_failure_prob', 'idle_power_w', 'max_power_w',
    'boot_power_w', 'drain_power_w', 'allocation_cost_per_s', 'cooldown_s',
)


##################################
### Ring scaling configuration ###
##################################

@dataclass(frozen=True)
class RingScalingConfig:
    """Parametri di capacità acquisibile, ritardi di transizione e profilo di potenza di un ring."""

    min_nodes: int = 0
    max_nodes: int | None = None
    boot_time_s: float = 5.0
    shutdown_time_s: float = 0.0
    provision_failure_prob: float = 0.0
    idle_power_w: float = 50.0
    max_power_w: float = 150.0
    boot_power_w: float | None = None
    drain_power_w: float | None = None
    allocation_cost_per_s: float = 0.0
    cooldown_s: float = 0.0

    def __post_init__(self) -> None:
        """Valida e normalizza gli invarianti di capacità, transizione e potenza del ring."""
        self._validate_capacity()
        self._validate_transitions()
        self._validate_power_and_costs()

    ### Properties ###

    @property
    def effective_boot_power_w(self) -> float:
        """Potenza assorbita durante l'acquisizione e il boot del nodo (W)."""
        return self.idle_power_w if self.boot_power_w is None else self.boot_power_w

    @property
    def effective_drain_power_w(self) -> float:
        """Potenza di base assorbita durante il drain del nodo (W)."""
        return self.idle_power_w if self.drain_power_w is None else self.drain_power_w

    ### Parsing ###

    @classmethod
    def parse(cls, data: object, *, prefix: str = _PREFIX) -> 'RingScalingConfig':
        """Parse e validazione della configurazione di scaling di un singolo ring."""
        if data is None:
            return cls()

        # Verifica la struttura della tabella e le chiavi ammesse; la validazione dei valori avviene in __post_init__.
        table = validate_mapping(data, prefix, optional=_OPTIONAL_FIELDS)
        try:
            return cls(**table)  # type: ignore[arg-type]
        except ValueError as error:
            if prefix != _PREFIX:
                raise ValueError(str(error).replace(_PREFIX, prefix, 1)) from error
            raise

    ### Validation helpers ###

    def _validate_capacity(self) -> None:
        """Verifica e normalizza la coerenza tra min_nodes e max_nodes."""
        min_nodes = nonnegative_integer(self.min_nodes, f'{_PREFIX}.min_nodes')
        max_nodes = optional_value(self.max_nodes, positive_integer, f'{_PREFIX}.max_nodes')
        if max_nodes is not None and min_nodes > max_nodes:
            raise ValueError(f'{_PREFIX}.min_nodes non può superare max_nodes')

        object.__setattr__(self, 'min_nodes', min_nodes)
        object.__setattr__(self, 'max_nodes', max_nodes)

    def _validate_transitions(self) -> None:
        """Verifica e normalizza tempi di boot, shutdown, cooldown e probabilità di fallimento."""
        object.__setattr__(self, 'boot_time_s', nonnegative_number(self.boot_time_s, f'{_PREFIX}.boot_time_s'))
        object.__setattr__(
            self, 'shutdown_time_s', nonnegative_number(self.shutdown_time_s, f'{_PREFIX}.shutdown_time_s'),
        )
        object.__setattr__(
            self,
            'provision_failure_prob',
            probability(self.provision_failure_prob, f'{_PREFIX}.provision_failure_prob'),
        )
        object.__setattr__(self, 'cooldown_s', nonnegative_number(self.cooldown_s, f'{_PREFIX}.cooldown_s'))

    def _validate_power_and_costs(self) -> None:
        """Verifica e normalizza il profilo di potenza (idle, max, boot, drain) e il costo di allocazione."""
        idle_w = nonnegative_number(self.idle_power_w, f'{_PREFIX}.idle_power_w')
        max_w = nonnegative_number(self.max_power_w, f'{_PREFIX}.max_power_w')
        if max_w < idle_w:
            raise ValueError(f'{_PREFIX}.max_power_w deve essere >= idle_power_w')

        object.__setattr__(self, 'idle_power_w', idle_w)
        object.__setattr__(self, 'max_power_w', max_w)
        object.__setattr__(
            self, 'boot_power_w', optional_value(self.boot_power_w, nonnegative_number, f'{_PREFIX}.boot_power_w'),
        )
        object.__setattr__(
            self, 'drain_power_w', optional_value(self.drain_power_w, nonnegative_number, f'{_PREFIX}.drain_power_w'),
        )
        object.__setattr__(
            self,
            'allocation_cost_per_s',
            nonnegative_number(self.allocation_cost_per_s, f'{_PREFIX}.allocation_cost_per_s'),
        )
