"""Configurazione dell'infrastruttura di una regione nello scenario.

Esempio TOML nello scenario (singola regione o dentro una regione in [regions.<nome>]):

    [[regions.edge.infrastructure.rings]]   # obbligatorio: chiave 'rings' (lista di ring)
    id = "edge-x86"
    arch = "amd64"
    memory_mb = 512
    cpus = 2.0
    nodes = [{ name = "x86-1" }]
"""

from dataclasses import dataclass

from simulator.utils.validation import validate_mapping

from .ring import _RingConfig

# Campi obbligatori della sezione [*.infrastructure].
_REQUIRED_FIELDS = ('rings',)


####################################
### Infrastructure configuration ###
####################################

@dataclass(frozen=True)
class _InfrastructureConfig:
    """Topologia dichiarativa dalla quale ogni replica costruisce i suoi nodi."""

    rings: tuple[_RingConfig, ...]

    ### Parsing ###

    @classmethod
    def parse(cls, infrastructure: object) -> '_InfrastructureConfig':
        """Parse e validazione della configurazione dell'infrastruttura regionale."""
        if infrastructure is None:
            return cls(())

        # Verifica la presenza dell'unica chiave ammessa (`rings`) e che sia una lista.
        table = validate_mapping(infrastructure, 'infrastructure', required=_REQUIRED_FIELDS)
        definitions = table['rings']
        if not isinstance(definitions, list):
            raise ValueError('infrastructure.rings deve essere una lista')

        # Valida i singoli ring e garantisce unicità di id, machine_tag e nomi dei nodi nella regione.
        return cls(cls._parse_rings(definitions))

    ### Validation helpers ###

    @staticmethod
    def _parse_rings(definitions: list[object]) -> tuple[_RingConfig, ...]:
        """Costruisce i ring verificando univocità di ring id, machine_tag e nodi nella regione."""
        rings: dict[str, _RingConfig] = {}
        seen_tags: set[str] = set()
        seen_nodes: set[str] = set()

        for definition in definitions:
            ring = _RingConfig.parse(definition)

            if ring.id in rings:
                raise ValueError(f'Ring già definito: {ring.id}')
            if ring.machine_tag in seen_tags:
                raise ValueError(f'Ring duplicato per il machine_tag: {ring.machine_tag}')

            for node in ring.nodes:
                if node.name in seen_nodes:
                    raise ValueError(f'Nodo già definito nella regione: {node.name}')
                seen_nodes.add(node.name)

            seen_tags.add(ring.machine_tag)
            rings[ring.id] = ring

        return tuple(rings.values())
