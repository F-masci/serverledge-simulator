"""Configurazione di un ring omogeneo di nodi nello scenario.

Esempio TOML nello scenario:

    [[regions.edge.infrastructure.rings]]
    id = "edge-x86"              # obbligatorio (univoco nella regione)
    arch = "amd64"               # obbligatorio
    memory_mb = 512              # obbligatorio (intero > 0, in MiB)
    cpus = 2.0                   # obbligatorio (numero > 0)
    machine_tag = "amd64/std"    # opzionale (default: arch; 1 ring = 1 machine_tag)
    replicas = 128               # opzionale (default: load_balancer_replicas o 128)
    nodes = [{ name = "x86-1" }] # obbligatorio (lista anche vuota di nodi)

    # Opzionale: parametri di scaling del ring (vedi simulator/io/scaler/ring.py)
    [regions.edge.infrastructure.rings.scaling]
    min_nodes = 1
    max_nodes = 4
"""

from dataclasses import dataclass

from simulator.utils.validation import (
    nonempty_string,
    optional_value,
    positive_integer,
    positive_number,
    validate_mapping,
)
from .node import _NodeConfig
from ..scaler import RingScalingConfig

# Campi obbligatori e opzionali della definizione di un ring.
_REQUIRED_FIELDS = ('id', 'arch', 'memory_mb', 'cpus', 'nodes')
_OPTIONAL_FIELDS = ('replicas', 'machine_tag', 'scaling', 'speed_factor')


##########################
### Ring configuration ###
##########################

@dataclass(frozen=True)
class _RingConfig:
    """Capacità comuni, machine_tag e nodi appartenenti a un anello omogeneo."""

    id: str
    arch: str
    machine_tag: str
    memory_mb: int
    cpus: float
    replicas: int | None
    nodes: tuple[_NodeConfig, ...]
    scaling: RingScalingConfig | None = None
    speed_factor: float = 1.0

    ### Parsing ###

    @classmethod
    def parse(cls, data: object) -> '_RingConfig':
        """Parse e validazione della configurazione di un ring."""
        # Verifica la struttura della tabella e le chiavi ammesse.
        table = validate_mapping(data, 'ring', required=_REQUIRED_FIELDS, optional=_OPTIONAL_FIELDS)

        # Estrae identità, architettura, tag e capacità condivise del ring.
        ring_id = nonempty_string(table['id'], 'ring.id')
        arch = nonempty_string(table['arch'], 'ring.arch')
        ring_tag = nonempty_string(table['machine_tag'], 'ring.machine_tag') if 'machine_tag' in table else arch
        memory_mb = positive_integer(table['memory_mb'], 'ring.memory_mb')
        cpus = positive_number(table['cpus'], 'ring.cpus')
        replicas = positive_integer(table['replicas'], 'ring.replicas') if 'replicas' in table else None
        speed_factor = positive_number(table.get('speed_factor', 1.0), 'ring.speed_factor')

        # Valida gli eventuali parametri di autoscaling del ring.
        scaling = optional_value(
            table.get('scaling'),
            lambda raw, prefix: RingScalingConfig.parse(raw, prefix=prefix),
            f'ring.{ring_id}.scaling',
        )

        # Valida i nodi del ring verificandone unicità e compatibilità del machine_tag.
        nodes = cls._parse_nodes(table['nodes'], ring_id, ring_tag)

        return cls(ring_id, arch, ring_tag, memory_mb, cpus, replicas, nodes, scaling, speed_factor)

    ### Validation helpers ###

    @staticmethod
    def _parse_nodes(definitions: object, ring_id: str, ring_tag: str) -> tuple[_NodeConfig, ...]:
        """Valida la lista dei nodi del ring verificando unicità dei nomi e coerenza del machine_tag."""
        if not isinstance(definitions, list):
            raise ValueError(f'I nodi del ring {ring_id} devono essere una lista')

        nodes: dict[str, _NodeConfig] = {}
        for definition in definitions:
            node = _NodeConfig.parse(definition)
            if node.name in nodes:
                raise ValueError(f'Nodo già definito nel ring {ring_id}: {node.name}')
            if node.machine_tag is not None and node.machine_tag != ring_tag:
                raise ValueError(
                    f'machine_tag del nodo {node.name} ({node.machine_tag}) '
                    f'incompatibile con il ring {ring_id} ({ring_tag})'
                )
            nodes[node.name] = node

        return tuple(nodes.values())
