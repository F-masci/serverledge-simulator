"""Configurazione di ingresso delle invocazioni nello scenario.

Esempio TOML nello scenario (tutti i parametri sono opzionali):

    [invocation]
    entry_region = "edge"   # opzionale (default: primary_region)
    entry_node = "edge-1"   # opzionale (default: None -> instradato dal load balancer)
    can_offload = true      # opzionale (default: false)
"""

from dataclasses import dataclass

from simulator.utils.validation import boolean, nonempty_string, validate_mapping

# Campi opzionali ammessi nella sezione [invocation].
_OPTIONAL_FIELDS = ('entry_node', 'entry_region', 'can_offload')


################################
### Invocation configuration ###
################################

@dataclass(frozen=True)
class _InvocationConfig:
    """Ingresso e autorizzazione all'offloading per gli arrivi generati."""

    entry_node: str | None = None
    can_offload: bool = False
    entry_region: str | None = None

    ### Parsing ###

    @classmethod
    def parse(cls, invocation: object) -> '_InvocationConfig':
        """Parse e validazione della configurazione di ingresso delle invocazioni."""
        if invocation is None:
            return cls()

        # Verifica la struttura della tabella e le chiavi ammesse.
        data = validate_mapping(invocation, 'invocation', optional=_OPTIONAL_FIELDS)

        # Estrae punto di ingresso (nodo/regione) e permesso di offloading.
        node = nonempty_string(data['entry_node'], 'invocation.entry_node') if 'entry_node' in data else None
        region = nonempty_string(data['entry_region'], 'invocation.entry_region') if 'entry_region' in data else None
        can_offload = boolean(data.get('can_offload', False), 'invocation.can_offload')

        return cls(node, can_offload, region)
