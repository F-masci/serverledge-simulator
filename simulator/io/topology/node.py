"""Configurazione di un singolo nodo nello scenario.

Esempio TOML nello scenario (dentro un ring):

    [[regions.edge.infrastructure.rings.nodes]]
    name = "edge-1"                       # obbligatorio (univoco nella regione)
    machine_tag = "amd64"                 # opzionale (default: machine_tag del ring)
    policy = "edgecloud"                  # opzionale (default: scheduler.policy)
    fallback_local = true                 # opzionale (default: scheduler.fallback_local)
    nearest_neighbors = ["edge-2"]        # opzionale (max 2 altri nodi della stessa regione)
    remote_region = "cloud"               # opzionale (regione remota censita in regions)
"""

from dataclasses import dataclass

from simulator.model.scheduling.offloading import SchedulingPolicy
from simulator.utils.validation import (
    boolean,
    enum_value,
    nonempty_string,
    string_sequence,
    validate_mapping,
)

# Campi obbligatori e opzionali della definizione di un nodo.
_REQUIRED_FIELDS = ('name',)
_OPTIONAL_FIELDS = ('machine_tag', 'policy', 'remote_region', 'fallback_local', 'nearest_neighbors')

# Numero massimo di vicini edge configurabili su un singolo nodo.
_MAX_NEIGHBORS = 2


##########################
### Node configuration ###
##########################

@dataclass(frozen=True)
class _NodeConfig:
    """Identità del nodo; architettura e capacità sono definite dal ring."""

    name: str
    machine_tag: str | None
    policy: SchedulingPolicy | None
    fallback_local: bool | None
    nearest_neighbors: tuple[str, ...] | None
    remote_region: str | None

    ### Parsing ###

    @classmethod
    def parse(cls, data: object) -> '_NodeConfig':
        """Parse e validazione della configurazione di un nodo."""
        # Verifica la struttura della tabella e le chiavi ammesse.
        table = validate_mapping(data, 'node', required=_REQUIRED_FIELDS, optional=_OPTIONAL_FIELDS)

        # Estrae identità e sovrascritture opzionali di tag, policy e offloading.
        name = nonempty_string(table['name'], 'node.name')
        tag = nonempty_string(table['machine_tag'], 'node.machine_tag') if 'machine_tag' in table else None
        policy = enum_value(table['policy'], SchedulingPolicy, 'node.policy') if 'policy' in table else None
        region = nonempty_string(table['remote_region'], 'node.remote_region') if 'remote_region' in table else None
        fallback = boolean(table['fallback_local'], 'node.fallback_local') if 'fallback_local' in table else None
        neighbors = cls._parse_neighbors(table['nearest_neighbors'], name) if 'nearest_neighbors' in table else None

        return cls(name, tag, policy, fallback, neighbors, region)

    ### Validation helpers ###

    @staticmethod
    def _parse_neighbors(raw_neighbors: object, node_name: str) -> tuple[str, ...]:
        """Valida l'elenco di al più due vicini edge distinti della stessa regione."""
        neighbors = string_sequence(raw_neighbors, 'node.nearest_neighbors', allow_empty=True, unique=True)
        if len(neighbors) > _MAX_NEIGHBORS or node_name in neighbors:
            raise ValueError('node.nearest_neighbors ammette fino a due altri nodi della stessa regione')
        return neighbors
