"""Configurazione dichiarativa delle funzioni lette dallo scenario.

Esempio TOML nello scenario:

    [[functions]]
    name = "inference"                    # obbligatorio (univoco)
    runtime = "python314"                 # obbligatorio (builtin o "custom")
    memory_mb = 128                       # obbligatorio (intero > 0, in MiB)
    cpu_demand = 1.0                      # obbligatorio (numero > 0)
    first_arrival_time = 0.5              # obbligatorio (secondi >= 0)
    arrival_rate = 3.0                    # obbligatorio (req/s > 0)
    service_rate = 2.0                    # obbligatorio (req/s > 0)

    custom_image = "myrepo/img:latest"    # opzionale (richiesto se runtime = "custom")
    max_concurrency = 1                   # opzionale (default: 1)
    supported_archs = ["amd64", "arm64"]  # opzionale (default: tutte le architetture)
    tag_pattern = "amd64*"                # opzionale (default: "")
    tar_function_code = ""                # opzionale (default: "")
    arrival_distribution = "poisson"      # opzionale (default: "poisson" | "deterministic" | ...)
    service_distribution = "gamma"        # opzionale (default: "gamma" | "deterministic" | ...)
    service_scv = 1.0                     # opzionale (SCV per distribuzioni che lo richiedono)
    code_load_time = 0.0                  # opzionale (default: 0.0 s)
"""

from collections.abc import Mapping
from dataclasses import dataclass

from simulator.model.execution.function import Function, FunctionProfile, RingServiceProfile
from simulator.model.execution.runtime import Runtime
from simulator.random import ArrivalDistribution, ArrivalPhase, ServiceDistribution
from simulator.utils.validation import (
    enum_value,
    mapping,
    nonempty_string,
    nonnegative_number,
    positive_integer,
    positive_number,
    string,
    string_sequence,
    validate_mapping,
)

# Campi obbligatori e opzionali di ciascuna voce [[functions]].
_REQUIRED_FIELDS = (
    'name', 'runtime', 'memory_mb', 'cpu_demand',
    'arrival_rate', 'service_rate', 'first_arrival_time',
)
_OPTIONAL_FIELDS = (
    'custom_image', 'max_concurrency', 'supported_archs', 'tag_pattern',
    'tar_function_code', 'arrival_distribution', 'arrival_scv', 'arrival_phases',
    'arrival_trace_path', 'service_distribution', 'service_scv', 'code_load_time',
    'slo_target_s', 'ring_service_profiles', 'ring_speed_factors',
)
_PHASE_REQUIRED_FIELDS = ('start_s', 'rate')
_RING_PROFILE_REQUIRED_FIELDS = ('service_rate',)
_RING_PROFILE_OPTIONAL_FIELDS = ('service_distribution', 'service_scv')


##############################
### Function configuration ###
##############################

@dataclass(frozen=True)
class _FunctionConfig:
    """Definizione della funzione letta dallo scenario prima della registrazione."""

    name: str
    runtime: Runtime
    memory_mb: int
    cpu_demand: float
    max_concurrency: int
    supported_archs: tuple[str, ...] | None
    profile: FunctionProfile
    tag_pattern: str
    tar_function_code: str

    ### Parsing ###

    @classmethod
    def parse(
        cls, data: object, *, startup_times: Mapping[str, float] | None = None,
    ) -> '_FunctionConfig':
        """Parse e validazione della configurazione di una funzione."""
        # Verifica la struttura della tabella e la presenza dei campi richiesti.
        table = validate_mapping(data, 'function', required=_REQUIRED_FIELDS, optional=_OPTIONAL_FIELDS)

        # Risolve il runtime (builtin o custom) applicando eventuali startup_times dello scenario.
        runtime = cls._parse_runtime(table, startup_times=startup_times)

        # Valida i requisiti hardware e di concorrenza della funzione.
        name = nonempty_string(table['name'], 'name')
        memory_mb = positive_integer(table['memory_mb'], 'memory_mb')
        cpu_demand = positive_number(table['cpu_demand'], 'cpu_demand')
        max_concurrency = positive_integer(table.get('max_concurrency', 1), 'max_concurrency')
        supported_archs = (
            string_sequence(table['supported_archs'], 'supported_archs')
            if 'supported_archs' in table
            else None
        )

        # Valida i metadati testuali opzionali (anche vuoti).
        tag_pattern = string(table.get('tag_pattern', ''), 'tag_pattern')
        tar_function_code = string(table.get('tar_function_code', ''), 'tar_function_code')

        # Costruisce il profilo stocastico degli arrivi e dei tempi di servizio.
        profile = cls._parse_profile(table)

        return cls(
            name=name,
            runtime=runtime,
            memory_mb=memory_mb,
            cpu_demand=cpu_demand,
            max_concurrency=max_concurrency,
            supported_archs=supported_archs,
            profile=profile,
            tag_pattern=tag_pattern,
            tar_function_code=tar_function_code,
        )

    ### Validation helpers ###

    @staticmethod
    def _parse_runtime(
        data: Mapping[str, object], *, startup_times: Mapping[str, float] | None,
    ) -> Runtime:
        """Valida il nome del runtime e l'eventuale immagine custom."""
        runtime_name = nonempty_string(data['runtime'], 'runtime')
        custom_image = nonempty_string(data['custom_image'], 'custom_image') if 'custom_image' in data else None
        return Runtime.get_runtime(runtime_name, custom_image=custom_image, startup_times=startup_times)

    @classmethod
    def _parse_profile(cls, data: Mapping[str, object]) -> FunctionProfile:
        """Estrae i parametri del profilo di arrivo, servizio e SLO della funzione."""
        arrival_phases = (
            cls._parse_arrival_phases(data['arrival_phases'])
            if 'arrival_phases' in data
            else None
        )
        ring_service_profiles = (
            cls._parse_ring_service_profiles(data['ring_service_profiles'])
            if 'ring_service_profiles' in data
            else {}
        )
        ring_speed_factors = (
            cls._parse_ring_speed_factors(data['ring_speed_factors'])
            if 'ring_speed_factors' in data
            else {}
        )

        return FunctionProfile(
            arrival_rate=data['arrival_rate'],
            service_rate=data['service_rate'],
            first_arrival_time=data['first_arrival_time'],
            arrival_distribution=enum_value(
                data.get('arrival_distribution', ArrivalDistribution.POISSON),
                ArrivalDistribution,
                'arrival_distribution',
            ),
            arrival_scv=data.get('arrival_scv'),
            arrival_phases=arrival_phases,
            arrival_trace_path=data.get('arrival_trace_path'),
            service_distribution=enum_value(
                data.get('service_distribution', ServiceDistribution.GAMMA),
                ServiceDistribution,
                'service_distribution',
            ),
            service_scv=data.get('service_scv'),
            code_load_time=data.get('code_load_time', 0),
            slo_target_s=data.get('slo_target_s'),
            ring_service_profiles=ring_service_profiles,
            ring_speed_factors=ring_speed_factors,
        )

    @staticmethod
    def _parse_ring_service_profiles(raw_profiles: object) -> dict[str, RingServiceProfile]:
        """Valida la mappa opzionale `ring_id -> profilo di servizio specifico`."""
        table = mapping(raw_profiles, 'ring_service_profiles')
        parsed: dict[str, RingServiceProfile] = {}
        for raw_ring_id, raw_entry in table.items():
            ring_id = nonempty_string(raw_ring_id, 'ring_service_profiles')
            entry = validate_mapping(
                raw_entry,
                f'ring_service_profiles.{ring_id}',
                required=_RING_PROFILE_REQUIRED_FIELDS,
                optional=_RING_PROFILE_OPTIONAL_FIELDS,
            )
            parsed[ring_id] = RingServiceProfile(
                service_rate=entry['service_rate'],
                service_distribution=entry.get('service_distribution'),
                service_scv=entry.get('service_scv'),
            )
        return parsed

    @staticmethod
    def _parse_ring_speed_factors(raw_factors: object) -> dict[str, float]:
        """Valida la mappa opzionale `ring_id -> speed_factor (> 0)` della funzione."""
        table = mapping(raw_factors, 'ring_speed_factors')
        return {
            nonempty_string(raw_ring_id, 'ring_speed_factors'): positive_number(
                raw_val, f'ring_speed_factors.{raw_ring_id}',
            )
            for raw_ring_id, raw_val in table.items()
        }

    @staticmethod
    def _parse_arrival_phases(raw_phases: object) -> tuple[ArrivalPhase, ...]:
        """Valida la lista non vuota di fasi temporali {start_s, rate}."""
        if not isinstance(raw_phases, list) or not raw_phases:
            raise ValueError('arrival_phases deve essere una lista non vuota di tabelle {start_s, rate}')

        parsed_phases: list[ArrivalPhase] = []
        for idx, entry in enumerate(raw_phases):
            phase = validate_mapping(entry, f'arrival_phases[{idx}]', required=_PHASE_REQUIRED_FIELDS)
            start_s = nonnegative_number(phase['start_s'], f'arrival_phases[{idx}].start_s')
            rate = positive_number(phase['rate'], f'arrival_phases[{idx}].rate')
            parsed_phases.append(ArrivalPhase(start_s=start_s, rate=rate))

        return tuple(parsed_phases)

    ### Model builder ###

    def build_function(self) -> Function:
        """Costruisce il modello della funzione con le relative regole di ammissione."""
        return Function(
            name=self.name,
            runtime=self.runtime,
            memory_mb=self.memory_mb,
            cpu_demand=self.cpu_demand,
            max_concurrency=self.max_concurrency,
            supported_archs=self.supported_archs,
            profile=self.profile,
            tag_pattern=self.tag_pattern,
            tar_function_code=self.tar_function_code,
        )
