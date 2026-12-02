"""Configurazione di una regione geografica nello scenario.

Esempio TOML nello scenario — regione simulata (mode = "simulated", default):

    [regions.edge]
    mode = "simulated"                    # opzionale (default: "simulated")
    has_load_balancer = true              # opzionale (default: true)
    load_balancer = "RoundRobin"          # opzionale (default: load_balancer globale)
    load_balancer_replicas = 128          # opzionale (default: globale o 128)
    offload_latency_s = 0.0               # opzionale (default: 0.0 s, RTT di default)
    # infrastructure = { rings = [...] }  # opzionale (default: nessun ring)
    # scaler = { mode = "PPO", ... }      # opzionale (default: scaler globale)

    [regions.edge.offload_latency_by_source_s]
    regional = 0.25                       # opzionale: regione sorgente -> RTT in secondi

Esempio TOML — regione sintetica (mode = "always_succeeds"):

    [regions.cloud]
    mode = "always_succeeds"              # obbligatorio per modalità sintetica
    service_time_s = 0.375                # opzionale (default: 0.0 s; solo in always_succeeds)
    offload_latency_s = 0.5               # opzionale (default: 0.0 s)
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from simulator.model.scheduling.load_balancer import LoadBalancerMode
from simulator.model.topology.region import RegionMode
from simulator.utils.validation import (
    boolean,
    enum_value,
    nonnegative_float_mapping,
    nonnegative_number,
    positive_integer,
    positive_number,
    validate_mapping,
)

from ..scaler import ScalerConfig
from .infrastructure import _InfrastructureConfig

# Campi opzionali ammessi nella sezione [regions.<nome>].
_OPTIONAL_FIELDS = (
    'mode', 'infrastructure', 'service_time_s', 'offload_latency_s', 'offload_latency_by_source_s',
    'has_load_balancer', 'load_balancer', 'load_balancer_replicas',
    'load_balancer_resource_cache', 'load_balancer_refresh_interval_s', 'scaler',
)

# Campi ammessi esclusivamente per regioni in modalità `simulated`.
_SIMULATED_ONLY_FIELDS = (
    'infrastructure', 'has_load_balancer', 'load_balancer', 'load_balancer_replicas',
    'load_balancer_resource_cache', 'load_balancer_refresh_interval_s', 'scaler',
)


############################
### Region configuration ###
############################

@dataclass(frozen=True)
class _RegionConfig:
    """Topologia, modalità di esecuzione, load balancer, scaler e latenze di una regione."""

    infrastructure: _InfrastructureConfig | None
    service_time_s: float = 0.0
    offload_latency_s: float = 0.0
    offload_latency_by_source_s: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))
    has_load_balancer: bool = True
    load_balancer: LoadBalancerMode | None = None
    load_balancer_replicas: int | None = None
    load_balancer_resource_cache: bool | None = None
    load_balancer_refresh_interval_s: float | None = None
    scaler: ScalerConfig | None = None

    ### Parsing ###

    @classmethod
    def parse(cls, name: str, data: object) -> '_RegionConfig':
        """Parse e validazione della configurazione di una regione."""
        prefix = f'regions.{name}'

        # Verifica la struttura della tabella e le chiavi ammesse.
        table = validate_mapping(data, prefix, optional=_OPTIONAL_FIELDS)

        # Estrae le latenze di offloading comuni a tutte le modalità regionali.
        latency = nonnegative_number(table.get('offload_latency_s', 0), f'{prefix}.offload_latency_s')
        latency_by_source = nonnegative_float_mapping(
            table.get('offload_latency_by_source_s', {}), f'{prefix}.offload_latency_by_source_s',
        )

        # Instrada il parsing in base alla modalità operativa della regione.
        mode = enum_value(table.get('mode', RegionMode.SIMULATED), RegionMode, f'{prefix}.mode')
        if mode is RegionMode.SIMULATED:
            return cls._parse_simulated(table, prefix, latency, latency_by_source)
        return cls._parse_always_succeeds(table, prefix, latency, latency_by_source)

    ### Mode-specific parsing ###

    @classmethod
    def _parse_simulated(
        cls,
        data: Mapping[str, object],
        prefix: str,
        latency: float,
        latency_by_source: Mapping[str, float],
    ) -> '_RegionConfig':
        """Costruisce la configurazione di una regione in modalità simulata."""
        if 'service_time_s' in data:
            raise ValueError(f'{prefix}.service_time_s richiede mode = "{RegionMode.ALWAYS_SUCCEEDS.value}"')

        # Estrae le sovrascritture opzionali di load balancer e scaler.
        has_lb = boolean(data['has_load_balancer'], f'{prefix}.has_load_balancer') if 'has_load_balancer' in data else True
        lb_mode = enum_value(data['load_balancer'], LoadBalancerMode, f'{prefix}.load_balancer') if 'load_balancer' in data else None
        lb_replicas = (
            positive_integer(data['load_balancer_replicas'], f'{prefix}.load_balancer_replicas')
            if 'load_balancer_replicas' in data
            else None
        )
        lb_cache = (
            boolean(data['load_balancer_resource_cache'], f'{prefix}.load_balancer_resource_cache')
            if 'load_balancer_resource_cache' in data
            else None
        )
        lb_refresh = (
            positive_number(data['load_balancer_refresh_interval_s'], f'{prefix}.load_balancer_refresh_interval_s')
            if 'load_balancer_refresh_interval_s' in data
            else None
        )
        scaler = ScalerConfig.parse(data['scaler'], prefix=f'{prefix}.scaler') if 'scaler' in data else None

        return cls(
            infrastructure=_InfrastructureConfig.parse(data.get('infrastructure')),
            service_time_s=0.0,
            offload_latency_s=latency,
            offload_latency_by_source_s=latency_by_source,
            has_load_balancer=has_lb,
            load_balancer=lb_mode,
            load_balancer_replicas=lb_replicas,
            load_balancer_resource_cache=lb_cache,
            load_balancer_refresh_interval_s=lb_refresh,
            scaler=scaler,
        )

    @classmethod
    def _parse_always_succeeds(
        cls,
        data: Mapping[str, object],
        prefix: str,
        latency: float,
        latency_by_source: Mapping[str, float],
    ) -> '_RegionConfig':
        """Costruisce la configurazione di una regione sintetica always_succeeds."""
        # Verifica che non siano stati specificati campi riservati alla modalità simulata.
        for field_name in _SIMULATED_ONLY_FIELDS:
            if field_name in data:
                raise ValueError(f'{prefix}.{field_name} richiede mode = "{RegionMode.SIMULATED.value}"')

        return cls(
            infrastructure=None,
            service_time_s=nonnegative_number(data.get('service_time_s', 0), f'{prefix}.service_time_s'),
            offload_latency_s=latency,
            offload_latency_by_source_s=latency_by_source,
            has_load_balancer=True,
        )

    ### Serialization ###

    def __getstate__(self) -> dict:
        """Serializza lo stato convertendo la vista immutabile in dizionario picklabile."""
        return {
            'infrastructure': self.infrastructure,
            'service_time_s': self.service_time_s,
            'offload_latency_s': self.offload_latency_s,
            'offload_latency_by_source_s': dict(self.offload_latency_by_source_s),
            'has_load_balancer': self.has_load_balancer,
            'load_balancer': self.load_balancer,
            'load_balancer_replicas': self.load_balancer_replicas,
            'load_balancer_resource_cache': self.load_balancer_resource_cache,
            'load_balancer_refresh_interval_s': self.load_balancer_refresh_interval_s,
            'scaler': self.scaler,
        }

    def __setstate__(self, state: dict) -> None:
        """Ripristina lo stato avvolgendo nuovamente offload_latency_by_source_s in MappingProxyType."""
        for key, value in state.items():
            if key == 'offload_latency_by_source_s':
                value = MappingProxyType(value)
            object.__setattr__(self, key, value)
