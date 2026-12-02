"""Configurazione dei container idle e dei tempi di avvio per immagine.

Esempio TOML nello scenario (tutti i parametri sono opzionali):

    [containers]
    idle_timeout = 600.0      # opzionale (default: 600.0 s)
    cleanup_interval = 30.0   # opzionale (default: 30.0 s)

    [containers.startup_times]
    "grussorusso/serverledge-python314" = 0.15  # opzionale: immagine Docker -> secondi di avvio
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from simulator.utils.validation import (
    nonnegative_float_mapping,
    nonnegative_number,
    positive_number,
    validate_mapping,
)

# Campi opzionali ammessi nella sezione [containers].
_OPTIONAL_FIELDS = ('idle_timeout', 'cleanup_interval', 'startup_times')


################################
### Containers configuration ###
################################

@dataclass(frozen=True)
class _ContainersConfig:
    """Politica per i container idle e tempi di avvio per immagine Docker."""

    idle_timeout: float
    cleanup_interval: float
    startup_times: Mapping[str, float]

    ### Parsing ###

    @classmethod
    def parse(cls, containers: object) -> '_ContainersConfig':
        """Parse e validazione della configurazione dei container."""
        # Normalizza la sezione assente in tabella vuota per applicare i default.
        raw = {} if containers is None else validate_mapping(containers, 'containers', optional=_OPTIONAL_FIELDS)

        # Estrae i parametri temporali di gestione dei container idle.
        idle_timeout = nonnegative_number(raw.get('idle_timeout', 600.0), 'containers.idle_timeout')
        cleanup_interval = positive_number(raw.get('cleanup_interval', 30.0), 'containers.cleanup_interval')

        # Valida la mappa immutabile immagine Docker -> durata di startup.
        startup_times = nonnegative_float_mapping(raw.get('startup_times', {}), 'containers.startup_times')

        return cls(idle_timeout, cleanup_interval, startup_times)

    ### Serialization ###

    def __getstate__(self) -> dict:
        """Serializza lo stato convertendo la vista immutabile in dizionario picklabile."""
        return {
            'idle_timeout': self.idle_timeout,
            'cleanup_interval': self.cleanup_interval,
            'startup_times': dict(self.startup_times),
        }

    def __setstate__(self, state: dict) -> None:
        """Ripristina lo stato avvolgendo nuovamente startup_times in MappingProxyType."""
        object.__setattr__(self, 'idle_timeout', state['idle_timeout'])
        object.__setattr__(self, 'cleanup_interval', state['cleanup_interval'])
        object.__setattr__(self, 'startup_times', MappingProxyType(state['startup_times']))
