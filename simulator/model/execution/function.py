"""Definizione delle funzioni e dei profili di simulazione."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from simulator.random.distributions import (
    ArrivalDistribution, ArrivalPhase, ArrivalProcess, DeterministicArrivalProcess,
    DeterministicServiceTime, GammaServiceTime, HyperexponentialArrivalProcess,
    PiecewiseArrivalProcess, PoissonArrivalProcess, ServiceDistribution, ServiceTime,
    TraceArrivalProcess,
)
from simulator.random.streams import RandomStreams
from simulator.utils.machine_tag import matches_machine_tag, validate_tag_pattern
from simulator.utils.validation import (
    enum_value, integer, nonempty_string, nonnegative_number, positive_integer, positive_number,
)
from .runtime import CustomRuntime, Runtime


@dataclass(frozen=True)
class RingServiceProfile:
    """Override del profilo di servizio di una funzione per uno specifico ring."""

    service_rate: float
    service_distribution: ServiceDistribution | None = None
    service_scv: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, 'service_rate', positive_number(self.service_rate, 'function.ring_service_profiles.service_rate'))
        if self.service_distribution is not None:
            dist = enum_value(self.service_distribution, ServiceDistribution, 'function.ring_service_profiles.service_distribution')
            object.__setattr__(self, 'service_distribution', dist)
        if self.service_scv is not None:
            if self.service_distribution is ServiceDistribution.DETERMINISTIC:
                raise ValueError('service_scv è ammesso solo per il servizio gamma')
            object.__setattr__(self, 'service_scv', positive_number(self.service_scv, 'function.ring_service_profiles.service_scv'))


@dataclass(frozen=True)
class FunctionSampler:
    """Campionatori di arrivo e servizio (globale e per-ring) associati a una funzione registrata."""

    arrivals: ArrivalProcess
    service: ServiceTime
    _profile: 'FunctionProfile | None' = field(default=None, repr=False, compare=False)
    _name: str = field(default='', repr=False, compare=False)
    _streams: RandomStreams | None = field(default=None, repr=False, compare=False)
    _ring_services: dict[str, ServiceTime] = field(default_factory=dict, repr=False, compare=False)

    def sample_service(self, ring_id: str | None = None, *, ring_speed_factor: float = 1.0) -> float:
        """Campiona il tempo di servizio secondo la gerarchia a 4 livelli per `(funzione, ring)`."""
        if self._profile is None or self._streams is None or ring_id is None:
            return self.service.sample()

        # Usa direttamente il sampler globale quando non è attivo alcun override o speed_factor sul ring.
        if (
            ring_id not in self._profile.ring_service_profiles
            and ring_id not in self._profile.ring_speed_factors
            and ring_speed_factor == 1.0
        ):
            return self.service.sample()

        ring_service = self._ring_services.get(ring_id)
        if ring_service is None:
            ring_service = self._profile.build_service_time(
                self._name, self._streams, ring_id=ring_id, ring_speed_factor=ring_speed_factor,
            )
            self._ring_services[ring_id] = ring_service
        return ring_service.sample()


@dataclass(frozen=True)
class FunctionProfile:
    """Tassi di arrivo e servizio della funzione simulata, in richieste al secondo."""

    arrival_rate: float
    service_rate: float
    first_arrival_time: float
    arrival_distribution: ArrivalDistribution = ArrivalDistribution.POISSON
    arrival_scv: float | None = None
    arrival_phases: tuple[ArrivalPhase, ...] | None = None
    arrival_trace_path: str | None = None
    service_distribution: ServiceDistribution = ServiceDistribution.GAMMA
    service_scv: float | None = None
    code_load_time: float = 0.0
    slo_target_s: float | None = None
    ring_service_profiles: Mapping[str, RingServiceProfile] = field(default_factory=lambda: MappingProxyType({}))
    ring_speed_factors: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        nonnegative_number(self.code_load_time, 'function.code_load_time')
        nonnegative_number(self.first_arrival_time, 'function.first_arrival_time')
        positive_number(self.arrival_rate, 'function.arrival_rate')
        positive_number(self.service_rate, 'function.service_rate')
        if self.slo_target_s is not None:
            positive_number(self.slo_target_s, 'function.slo_target_s')

        arrival_dist = enum_value(self.arrival_distribution, ArrivalDistribution, 'arrival_distribution')
        object.__setattr__(self, 'arrival_distribution', arrival_dist)
        if arrival_dist is ArrivalDistribution.TRACE and not self.arrival_trace_path:
            raise ValueError('arrival_trace_path è obbligatorio per arrival_distribution = "trace"')
        if self.arrival_trace_path is not None and arrival_dist is not ArrivalDistribution.TRACE:
            raise ValueError('arrival_trace_path è ammesso solo per arrival_distribution = "trace"')
        if self.arrival_scv is not None:
            if arrival_dist is not ArrivalDistribution.HYPEREXPONENTIAL:
                raise ValueError('arrival_scv è ammesso solo per arrival_distribution = "hyperexponential"')
            if self.arrival_scv <= 1.0:
                raise ValueError('function.arrival_scv deve essere > 1.0')
        if self.arrival_phases is not None:
            if not self.arrival_phases:
                raise ValueError('function.arrival_phases non può essere vuoto')
            prev_start = -1.0
            for phase in self.arrival_phases:
                if not isinstance(phase, ArrivalPhase):
                    raise ValueError('ogni elemento di function.arrival_phases deve essere un ArrivalPhase')
                if phase.start_s <= prev_start:
                    raise ValueError('function.arrival_phases deve avere start_s strettamente crescenti')
                prev_start = phase.start_s

        service_dist = enum_value(self.service_distribution, ServiceDistribution, 'service_distribution')
        object.__setattr__(self, 'service_distribution', service_dist)
        if self.service_scv is not None:
            if service_dist is not ServiceDistribution.GAMMA:
                raise ValueError('service_scv è ammesso solo per il servizio gamma')
            positive_number(self.service_scv, 'function.service_scv')

        # Normalizza le mappe opzionali per-ring in viste immutabili validate.
        profiles = {
            nonempty_string(ring_id, 'function.ring_service_profiles'): profile
            for ring_id, profile in self.ring_service_profiles.items()
        }
        for ring_id, profile in profiles.items():
            if not isinstance(profile, RingServiceProfile):
                raise ValueError(f'function.ring_service_profiles.{ring_id} deve essere un RingServiceProfile')
            effective_dist = profile.service_distribution or service_dist
            if profile.service_scv is not None and effective_dist is not ServiceDistribution.GAMMA:
                raise ValueError('service_scv è ammesso solo per il servizio gamma')
        object.__setattr__(self, 'ring_service_profiles', MappingProxyType(profiles))

        factors = {
            nonempty_string(ring_id, 'function.ring_speed_factors'): positive_number(
                factor, f'function.ring_speed_factors.{ring_id}',
            )
            for ring_id, factor in self.ring_speed_factors.items()
        }
        object.__setattr__(self, 'ring_speed_factors', MappingProxyType(factors))

    def resolve_service_params(
        self, ring_id: str | None = None, *, ring_speed_factor: float = 1.0,
    ) -> tuple[float, ServiceDistribution, float | None]:
        """Risolve i parametri di servizio `(service_rate, distribution, scv)` per `(funzione, ring)`.

        Ordine di priorità (dal più specifico al più generale):
            1. Profilo di servizio specifico della funzione sul ring.
            2. `speed_factor` specifico della funzione sul ring.
            3. `speed_factor` globale del ring.
            4. Profilo di servizio globale della funzione.
        """
        # Livello 1: profilo specifico della funzione sul ring (vince su qualsiasi speed_factor).
        if ring_id is not None and ring_id in self.ring_service_profiles:
            override = self.ring_service_profiles[ring_id]
            distribution = override.service_distribution or self.service_distribution

            # Usa l'SCV dell'override se presente; altrimenti eredita quello della funzione solo per gamma.
            if override.service_scv is not None:
                scv = override.service_scv
            elif distribution is ServiceDistribution.GAMMA:
                scv = self.service_scv
            else:
                scv = None

            return override.service_rate, distribution, scv

        # Livello 2: speed_factor specifico della funzione sul ring (scala il service_rate globale).
        if ring_id is not None and ring_id in self.ring_speed_factors:
            factor = self.ring_speed_factors[ring_id]
            return self.service_rate * factor, self.service_distribution, self.service_scv

        # Livello 3: speed_factor globale del ring (scala il service_rate globale).
        if ring_speed_factor != 1.0:
            return self.service_rate * ring_speed_factor, self.service_distribution, self.service_scv

        # Livello 4: profilo globale della funzione (nessun override né fattore di scala).
        return self.service_rate, self.service_distribution, self.service_scv

    def build_service_time(
        self,
        name: str,
        streams: RandomStreams,
        *,
        ring_id: str | None = None,
        ring_speed_factor: float = 1.0,
    ) -> ServiceTime:
        """Costruisce il generatore di tempi di servizio risolto per il ring indicato (o globale)."""
        rate, dist, scv = self.resolve_service_params(ring_id, ring_speed_factor=ring_speed_factor)
        mean = 1 / rate
        if dist is ServiceDistribution.DETERMINISTIC:
            return DeterministicServiceTime(mean)

        stream_id = name if ring_id is None else f'{name}@{ring_id}'
        return GammaServiceTime(mean, 1.0 if scv is None else scv, streams, stream_id=stream_id)

    def build_sampler(
        self, name: str, streams: RandomStreams,
    ) -> FunctionSampler:
        """Costruisce i campionatori del profilo per la registrazione."""
        arrivals: ArrivalProcess
        if self.arrival_distribution is ArrivalDistribution.TRACE:
            assert self.arrival_trace_path is not None
            arrivals = TraceArrivalProcess(self.arrival_trace_path, function_name=name)
        elif self.arrival_phases is not None:
            arrivals = PiecewiseArrivalProcess(
                self.arrival_phases,
                distribution=self.arrival_distribution,
                scv=self.arrival_scv,
                streams=streams,
                stream_id=name,
            )
        elif self.arrival_distribution is ArrivalDistribution.DETERMINISTIC:
            arrivals = DeterministicArrivalProcess(self.arrival_rate)
        elif self.arrival_distribution is ArrivalDistribution.HYPEREXPONENTIAL:
            scv = 2.0 if self.arrival_scv is None else self.arrival_scv
            arrivals = HyperexponentialArrivalProcess(self.arrival_rate, scv, streams, stream_id=name)
        else:
            arrivals = PoissonArrivalProcess(self.arrival_rate, streams, stream_id=name)

        service = self.build_service_time(name, streams)
        return FunctionSampler(arrivals, service, _profile=self, _name=name, _streams=streams)

    #####################
    ### Serialization ###
    #####################

    def __getstate__(self) -> dict:
        """Serializza lo stato convertendo le viste immutabili in dizionari picklabili."""
        return {
            **self.__dict__,
            'ring_service_profiles': dict(self.ring_service_profiles),
            'ring_speed_factors': dict(self.ring_speed_factors),
        }

    def __setstate__(self, state: dict) -> None:
        """Ripristina lo stato riavvolgendo le mappe per-ring in MappingProxyType."""
        for key, value in state.items():
            if key in ('ring_service_profiles', 'ring_speed_factors'):
                value = MappingProxyType(value)
            object.__setattr__(self, key, value)

    def __str__(self) -> str:
        """Restituisce una descrizione leggibile del profilo di simulazione."""
        return (
            f'FunctionProfile(arrival_rate={self.arrival_rate}, '
            f'service_rate={self.service_rate}, '
            f'arrival_distribution={self.arrival_distribution}, '
            f'service_distribution={self.service_distribution})'
        )

    def to_dict(self) -> dict:
        """Restituisce il profilo di simulazione in formato serializzabile."""
        return {
            'arrival_rate': self.arrival_rate,
            'service_rate': self.service_rate,
            'first_arrival_time': self.first_arrival_time,
            'arrival_distribution': self.arrival_distribution,
            'service_distribution': self.service_distribution,
            'service_scv': self.service_scv,
            'code_load_time': self.code_load_time,
        }

    def to_json(self) -> str:
        """Serializza il profilo per la stampa o l'esportazione."""
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False)


@dataclass(frozen=True)
class Function:
    """Configurazione della funzione con un eventuale profilo di simulazione.

    supported_archs contiene la compatibilità già risolta alla registrazione;
    per immagini custom deve essere fornita dal chiamante.
    """

    name: str
    memory_mb: int
    cpu_demand: float
    runtime: Runtime
    max_concurrency: int = 1
    supported_archs: tuple[str, ...] | None = None
    tag_pattern: str = ''
    tar_function_code: str = ''
    profile: FunctionProfile | None = None
    sampler: FunctionSampler | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError('Nome funzione obbligatorio')
        positive_integer(self.memory_mb, 'function.memory_mb')
        positive_number(self.cpu_demand, 'function.cpu_demand')
        integer(self.max_concurrency, 'function.max_concurrency')
        if self.supported_archs is None and isinstance(self.runtime, CustomRuntime):
            raise ValueError('Specificare le architetture risolte per la immagine custom')
        # Nota: nell'API Go (internal/api/api.go) i runtime integrati ricevono sempre
        # ('amd64', 'arm64'); il simulatore consente di restringerli nello scenario per
        # modellare vincoli architetturali senza dover dichiarare immagini custom.
        archs = ('amd64', 'arm64') if self.supported_archs is None else tuple(self.supported_archs)
        if not archs:
            raise ValueError('supported_archs non può essere vuoto')
        validate_tag_pattern(self.tag_pattern)
        object.__setattr__(self, 'supported_archs', archs)
        object.__setattr__(self, 'max_concurrency',
                           self.runtime.effective_concurrency(self.max_concurrency))

    @property
    def cold_start_time(self) -> float:
        """Somma il tempo di avvio dell'immagine e il caricamento del codice."""
        return self.runtime.startup_time + (self.profile.code_load_time if self.profile else 0.0)

    @property
    def slo_target_s(self) -> float | None:
        """Soglia SLO della funzione in secondi, se configurata."""
        return self.profile.slo_target_s if self.profile else None

    def supports_arch(self, arch: str) -> bool:
        return arch in self.supported_archs

    def supports_machine_tag(self, machine_tag: str) -> bool:
        return matches_machine_tag(machine_tag, self.tag_pattern)

    #####################
    ### Serialization ###
    #####################

    def __str__(self) -> str:
        return self.name

    def to_dict(self) -> dict:
        """Restituisce la configurazione della funzione in formato serializzabile."""
        return {
            'name': self.name,
            'memory_mb': self.memory_mb,
            'cpu_demand': self.cpu_demand,
            'runtime': self.runtime.to_dict(),
            'max_concurrency': self.max_concurrency,
            'supported_archs': list(self.supported_archs) if self.supported_archs is not None else None,
            'tag_pattern': self.tag_pattern,
            'tar_function_code': self.tar_function_code,
            'cold_start_time_s': self.cold_start_time,
            'profile': self.profile.to_dict() if self.profile is not None else None,
        }

    def to_json(self) -> str:
        """Serializza la funzione per la stampa o l'esportazione."""
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False)
