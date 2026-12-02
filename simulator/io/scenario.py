"""Lettura e validazione dei parametri di scenario da formati diversi (TOML, YAML, JSON)."""

import json
import tomllib
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import TextIO

from simulator.model.execution.function import Function, FunctionProfile
from simulator.model.execution.runtime import BuiltinRuntime, CustomRuntime, Runtime
from simulator.model.scheduling.load_balancer import LoadBalancerMode
from simulator.random.streams import RandomStreams
from simulator.utils.validation import (
    boolean,
    enum_value,
    nonempty_string,
    nonnegative_integer,
    optional_value,
    positive_integer,
    positive_number,
    validate_mapping,
)

from .execution import _ContainersConfig, _InvocationConfig, _SchedulerConfig
from .functions import _FunctionConfig
from .scaler import ScalerConfig
from .topology import _InfrastructureConfig, _RegionConfig

# Sezioni ammesse nella radice di un file di scenario.
_ALLOWED_SCENARIO_FIELDS = (
    'functions', 'function', 'seed', 'infrastructure', 'containers', 'scheduler',
    'load_balancer', 'load_balancer_replicas', 'load_balancer_resource_cache',
    'load_balancer_refresh_interval_s', 'scaler', 'invocation', 'regions', 'primary_region',
)


##############################
### Scenario configuration ###
##############################

@dataclass(frozen=True, init=False)
class Scenario:
    """Configurazione della simulazione e registro immutabile delle funzioni."""

    function_registry: Mapping[str, Function] = field(init=False, repr=False)
    scheduler: _SchedulerConfig
    containers: _ContainersConfig
    regions: Mapping[str, _RegionConfig]
    primary_region: str
    invocation: _InvocationConfig
    load_balancer: LoadBalancerMode
    load_balancer_replicas: int | None
    load_balancer_resource_cache: bool
    load_balancer_refresh_interval_s: float
    scaler: ScalerConfig
    seed: int = 12345

    def __init__(
        self,
        functions: Iterable[Function | Mapping[str, object]],
        seed: int = 12345,
        *,
        infrastructure: Mapping[str, object] | None = None,
        containers: Mapping[str, object] | None = None,
        scheduler: Mapping[str, object] | None = None,
        load_balancer: LoadBalancerMode | str = LoadBalancerMode.ARCHITECTURE_UNAWARE,
        load_balancer_replicas: int | None = None,
        load_balancer_resource_cache: bool = True,
        load_balancer_refresh_interval_s: float = 30.0,
        scaler: ScalerConfig | Mapping[str, object] | str | None = None,
        invocation: Mapping[str, object] | None = None,
        regions: Mapping[str, object] | None = None,
        primary_region: str | None = None,
    ) -> None:
        """Valida le sezioni dello scenario e registra le funzioni."""
        # Valida i parametri globali di simulazione e del load balancer.
        object.__setattr__(self, 'seed', nonnegative_integer(seed, 'seed'))
        object.__setattr__(self, 'load_balancer', enum_value(load_balancer, LoadBalancerMode, 'load_balancer'))
        object.__setattr__(
            self,
            'load_balancer_replicas',
            optional_value(load_balancer_replicas, positive_integer, 'load_balancer_replicas'),
        )
        object.__setattr__(
            self,
            'load_balancer_resource_cache',
            boolean(load_balancer_resource_cache, 'load_balancer_resource_cache'),
        )
        object.__setattr__(
            self,
            'load_balancer_refresh_interval_s',
            positive_number(load_balancer_refresh_interval_s, 'load_balancer_refresh_interval_s'),
        )

        # Valida le sottosezioni globali di scaler, scheduler e container.
        object.__setattr__(self, 'scaler', ScalerConfig.parse(scaler))
        object.__setattr__(self, 'scheduler', _SchedulerConfig.parse(scheduler))
        object.__setattr__(self, 'containers', _ContainersConfig.parse(containers))

        # Valida la topologia regionale e la configurazione di ingresso delle invocazioni.
        self._configure_regions(regions, primary_region, infrastructure, _InvocationConfig.parse(invocation))

        # Costruisce il registro funzioni in sola lettura con i flussi PRNG dedicati.
        registry = self._register_functions(functions)
        object.__setattr__(self, 'function_registry', MappingProxyType(registry))

    ### Loading from file ###

    @classmethod
    def load(cls, path: str | Path) -> 'Scenario':
        """Carica e valida uno scenario dal formato indicato dall'estensione."""
        # Legge il file sorgente scegliendo il parser in base all'estensione.
        data = cls._read_file(Path(path))

        # Valida le chiavi ammesse alla radice dello scenario.
        table = validate_mapping(data, 'scenario', optional=_ALLOWED_SCENARIO_FIELDS)

        # Normalizza la forma a funzione singola nella lista attesa dal costruttore.
        definitions = cls._extract_function_definitions(table)

        return cls(
            functions=definitions,
            seed=table.get('seed', 12345),
            infrastructure=table.get('infrastructure'),
            containers=table.get('containers'),
            scheduler=table.get('scheduler'),
            load_balancer=table.get('load_balancer', LoadBalancerMode.ARCHITECTURE_UNAWARE),
            load_balancer_replicas=table.get('load_balancer_replicas'),
            load_balancer_resource_cache=table.get('load_balancer_resource_cache', True),
            load_balancer_refresh_interval_s=table.get('load_balancer_refresh_interval_s', 30.0),
            scaler=table.get('scaler'),
            invocation=table.get('invocation'),
            regions=table.get('regions'),
            primary_region=table.get('primary_region'),
        )

    @classmethod
    def _read_file(cls, path: Path) -> object:
        """Seleziona il lettore (YAML, TOML o JSON) dall'estensione e legge il file."""
        readers = {
            '.yaml': cls._read_yaml,
            '.yml': cls._read_yaml,
            '.toml': cls._read_toml,
            '.json': cls._read_json,
        }
        reader = readers.get(path.suffix.lower())
        if reader is None:
            raise ValueError(f'Formato scenario non supportato: {path.suffix or "senza estensione"}')

        with path.open(encoding='utf-8') as source:
            return reader(source)

    @staticmethod
    def _extract_function_definitions(data: Mapping[str, object]) -> list[object]:
        """Normalizza `function` / `functions` nella lista di definizioni di funzioni."""
        if 'function' in data and 'functions' in data:
            raise ValueError('Usare un solo campo tra function e functions')

        definitions = [data['function']] if 'function' in data else data.get('functions')
        if not isinstance(definitions, list):
            raise ValueError('functions deve essere una lista di definizioni')

        return definitions

    @staticmethod
    def _read_yaml(source: TextIO) -> object:
        """Legge la configurazione YAML."""
        import yaml

        try:
            return yaml.safe_load(source)
        except yaml.YAMLError as error:
            raise ValueError(f'YAML non valido: {error}') from error

    @staticmethod
    def _read_toml(source: TextIO) -> object:
        """Legge la configurazione TOML."""
        return tomllib.loads(source.read())

    @staticmethod
    def _read_json(source: TextIO) -> object:
        """Legge la configurazione JSON."""
        return json.load(source)

    ### Region validation ###

    def _configure_regions(
        self,
        regions: Mapping[str, object] | None,
        primary_region: str | None,
        infrastructure: Mapping[str, object] | None,
        invocation: _InvocationConfig,
    ) -> None:
        """Valida la topologia regionale e registra la configurazione di ingresso."""
        primary_name = optional_value(primary_region, nonempty_string, 'primary_region')
        configured, primary = self._parse_regions_map(regions, primary_name, infrastructure)

        # Verifica coerenza della regione primaria e della regione di ingresso.
        self._validate_entry_region(configured, primary, invocation)

        # Verifica che latenze per origine e destinazioni remote puntino ad altre regioni censite.
        self._validate_region_references(configured)

        # Espone la configurazione regionale in sola lettura.
        object.__setattr__(self, 'primary_region', primary)
        object.__setattr__(self, 'regions', MappingProxyType(configured))
        object.__setattr__(self, 'invocation', invocation)

    @staticmethod
    def _parse_regions_map(
        regions: Mapping[str, object] | None,
        primary_region: str | None,
        infrastructure: Mapping[str, object] | None,
    ) -> tuple[dict[str, _RegionConfig], str]:
        """Costruisce la mappa delle regioni e determina la regione primaria."""
        if regions is None:
            primary = primary_region or 'default'
            infrastructure_config = _InfrastructureConfig.parse(infrastructure)
            return {primary: _RegionConfig(infrastructure=infrastructure_config)}, primary

        if infrastructure is not None:
            raise ValueError('Con regions, dichiarare infrastructure dentro ogni regione')
        if not isinstance(regions, Mapping) or not regions:
            raise ValueError('regions deve essere una tabella di regioni non vuota')

        configured: dict[str, _RegionConfig] = {}
        for raw_name, definition in regions.items():
            name = nonempty_string(raw_name, 'regions (nome)')
            configured[name] = _RegionConfig.parse(name, definition)

        return configured, primary_region or next(iter(configured))

    @staticmethod
    def _validate_entry_region(
        configured: Mapping[str, _RegionConfig], primary: str, invocation: _InvocationConfig,
    ) -> None:
        """Verifica che la regione primaria e la regione di ingresso siano valide."""
        if primary not in configured:
            raise ValueError(f'primary_region sconosciuta: {primary}')

        entry = invocation.entry_region or primary
        if entry not in configured:
            raise ValueError(f'invocation.entry_region sconosciuta: {entry}')
        if configured[entry].infrastructure is None and invocation.entry_node:
            raise ValueError(f'La regione {entry} accetta invocazioni a livello di regione')

    @classmethod
    def _validate_region_references(cls, configured: Mapping[str, _RegionConfig]) -> None:
        """Verifica che latenze sorgente e destinazioni remote puntino ad altre regioni censite."""
        for name, region in configured.items():
            for source in region.offload_latency_by_source_s:
                if source not in configured or source == name:
                    raise ValueError(
                        f"regions.{name}.offload_latency_by_source_s richiede un'altra regione censita: {source}"
                    )
            if region.infrastructure is not None:
                cls._validate_node_remote_regions(name, region.infrastructure, configured)

    @staticmethod
    def _validate_node_remote_regions(
        region_name: str, infrastructure: _InfrastructureConfig, configured: Mapping[str, _RegionConfig],
    ) -> None:
        """Verifica le destinazioni remote dichiarate sui nodi di una regione."""
        for ring in infrastructure.rings:
            for node in ring.nodes:
                remote = node.remote_region
                if remote is not None and (remote not in configured or remote == region_name):
                    raise ValueError(f"node.remote_region deve indicare un'altra regione censita: {remote}")

    ### Function registration ###

    def _register_functions(
        self, definitions: Iterable[Function | Mapping[str, object]],
    ) -> OrderedDict[str, Function]:
        """Costruisce l'anagrafica e assegna i flussi PRNG di arrivo e servizio."""
        registry: OrderedDict[str, Function] = OrderedDict()
        streams = RandomStreams(self.seed)

        for index, definition in enumerate(definitions):
            function = self._parse_function_definition(index, definition)

            # Verifica presenza del profilo stocastico e unicità del nome funzione.
            profile = function.profile
            if not isinstance(profile, FunctionProfile):
                raise ValueError(f'Profilo di simulazione mancante o non valido per {function.name}')
            if function.name in registry:
                raise ValueError(f'Funzione già registrata: {function.name}')

            runtime = self._resolve_function_runtime(definition, function)
            sampler = profile.build_sampler(function.name, streams)
            registry[function.name] = replace(function, runtime=runtime, sampler=sampler)

        if not registry:
            raise ValueError('Lo scenario richiede almeno una funzione')

        return registry

    def _parse_function_definition(self, index: int, definition: Function | Mapping[str, object]) -> Function:
        """Converte una definizione di funzione in oggetto Function."""
        if isinstance(definition, Function):
            return definition
        try:
            function_config = _FunctionConfig.parse(definition, startup_times=self.containers.startup_times)
            return function_config.build_function()
        except ValueError as error:
            raise ValueError(f'functions[{index}]: {error}') from error

    def _resolve_function_runtime(
        self, definition: Function | Mapping[str, object], function: Function,
    ) -> Runtime:
        """Applica i tempi di startup dello scenario anche alle funzioni già istanziate."""
        runtime = function.runtime
        if not isinstance(definition, Function):
            return runtime

        name = runtime.name if isinstance(runtime, BuiltinRuntime) else 'custom'
        image = runtime.image if isinstance(runtime, CustomRuntime) else None
        return Runtime.get_runtime(
            name=name,
            custom_image=image,
            startup_time=runtime.startup_time,
            startup_times=self.containers.startup_times,
        )

    ### Serialization ###

    def __getstate__(self) -> dict:
        """Serializza lo stato convertendo le viste immutabili in dizionari picklabili."""
        return {
            'function_registry': dict(self.function_registry),
            'scheduler': self.scheduler,
            'containers': self.containers,
            'regions': dict(self.regions),
            'primary_region': self.primary_region,
            'invocation': self.invocation,
            'load_balancer': self.load_balancer,
            'load_balancer_replicas': self.load_balancer_replicas,
            'load_balancer_resource_cache': self.load_balancer_resource_cache,
            'load_balancer_refresh_interval_s': self.load_balancer_refresh_interval_s,
            'scaler': self.scaler,
            'seed': self.seed,
        }

    def __setstate__(self, state: dict) -> None:
        """Ripristina lo stato avvolgendo nuovamente function_registry e regions in MappingProxyType."""
        for key, value in state.items():
            if key in ('function_registry', 'regions'):
                value = MappingProxyType(value)
            object.__setattr__(self, key, value)
