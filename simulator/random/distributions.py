"""Distribuzioni degli interarrivi e delle durate di servizio, separate dalle funzioni."""

import csv
import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from math import sqrt
from pathlib import Path
from typing import TextIO

from simulator.utils.validation import enum_value, finite_number, nonnegative_number, one_of, positive_number

from .streams import RandomStreams, StreamKind

# Chiavi riconosciute per i timestamp nelle tracce esterne (CSV e JSONL).
_TRACE_TIMESTAMP_KEYS = ('arrival_s', 'timestamp_s', 'time_s')


##########################
### Validation helpers ###
##########################

def _h2_branch_probability(scv: float) -> float:
    """Valida `scv > 1` e calcola la probabilità `p1` del ramo H2 a medie bilanciate."""
    resolved = finite_number(scv, 'arrival_scv')
    if resolved <= 1.0:
        raise ValueError('arrival_scv per distribuzione hyperexponential deve essere > 1.0')

    # Formula derivata da SCV = 2 * p1 * (1 - p1) / (p1 + (1 - p1))^2 con medie bilanciate.
    return 0.5 * (1.0 + sqrt((resolved - 1.0) / (resolved + 1.0)))


#########################
### Distribution kinds ###
#########################

class ArrivalDistribution(StrEnum):
    """Distribuzioni supportate per i processi di arrivo delle richieste."""

    POISSON = 'poisson'
    HYPEREXPONENTIAL = 'hyperexponential'
    DETERMINISTIC = 'deterministic'
    TRACE = 'trace'


class ServiceDistribution(StrEnum):
    """Distribuzioni supportate per la durata di servizio delle invocazioni."""

    EXPONENTIAL = 'exponential'
    GAMMA = 'gamma'
    DETERMINISTIC = 'deterministic'


_PIECEWISE_DISTRIBUTIONS = (
    ArrivalDistribution.POISSON,
    ArrivalDistribution.HYPEREXPONENTIAL,
    ArrivalDistribution.DETERMINISTIC,
)


@dataclass(frozen=True)
class ArrivalPhase:
    """Singola fase temporale di un processo di arrivi a tratti."""

    start_s: float  # Istante di inizio della fase in secondi (>= 0).
    rate: float     # Tasso medio di arrivo nella fase in richieste/secondo (> 0).

    def __post_init__(self) -> None:
        object.__setattr__(self, 'start_s', nonnegative_number(self.start_s, 'arrival_phases.start_s'))
        object.__setattr__(self, 'rate', positive_number(self.rate, 'arrival_phases.rate'))


@dataclass(frozen=True)
class _PhaseProcess:
    """Fase compilata che associa l'istante di inizio al processo di arrivi attivo."""

    start_s: float
    process: 'ArrivalProcess'


#########################
### Arrival processes ###
#########################

class ArrivalProcess(ABC):
    """Contratto comune per i processi di generazione degli interarrivi."""

    @abstractmethod
    def next_iat(self, now: float = 0.0) -> float:
        """Restituisce l'intervallo in secondi prima del prossimo arrivo a partire da `now`."""


class PoissonArrivalProcess(ArrivalProcess):
    """Processo di arrivi Poisson omogeneo con tasso espresso in richieste al secondo."""

    def __init__(self, rate: float, streams: RandomStreams, stream_id: str) -> None:
        # Tasso medio di arrivo e interarrivo medio (parametro di scala esponenziale).
        self._rate = positive_number(rate, 'rate')
        self._scale = positive_number(1 / self._rate, 'interarrivo medio')

        # Stream PRNG dedicato agli arrivi della funzione.
        self._rng = streams.stream(StreamKind.ARRIVAL, stream_id)

    ### Parameters ###

    @property
    def rate(self) -> float:
        return self._rate

    ### Sampling ###

    def next_iat(self, now: float = 0.0) -> float:
        """Campiona un interarrivo esponenziale di media 1 / rate."""
        return float(self._rng.exponential(self._scale))


class HyperexponentialArrivalProcess(ArrivalProcess):
    """
    Processo di arrivi iperesponenziale H2 a medie bilanciate (SCV > 1).

    Produce interarrivi con media esatta `1 / rate` e variabilità `scv = Var / Mean^2 > 1`,
    modellando carichi serverless bursty.
    """

    def __init__(
        self, rate: float, scv: float, streams: RandomStreams, stream_id: str,
    ) -> None:
        # Parametrizzazione H2 a medie bilanciate: p1 / mu1 = p2 / mu2 = 1 / (2 * rate).
        self._rate = positive_number(rate, 'rate')
        self._p1 = _h2_branch_probability(scv)
        self._scv = float(scv)
        self._scale1 = 1.0 / (2.0 * self._p1 * self._rate)
        self._scale2 = 1.0 / (2.0 * (1.0 - self._p1) * self._rate)

        # Stream PRNG dedicato agli arrivi della funzione.
        self._rng = streams.stream(StreamKind.ARRIVAL, stream_id)

    ### Parameters ###

    @property
    def rate(self) -> float:
        return self._rate

    @property
    def scv(self) -> float:
        return self._scv

    ### Sampling ###

    def next_iat(self, now: float = 0.0) -> float:
        """Campiona un interarrivo H2 con media 1 / rate e SCV configurato."""
        scale = self._scale1 if self._rng.random() < self._p1 else self._scale2
        return float(self._rng.exponential(scale))


class DeterministicArrivalProcess(ArrivalProcess):
    """Processo di arrivi deterministico con intervallo costante pari a 1 / rate."""

    def __init__(self, rate: float) -> None:
        # Tasso costante e intervallo fisso tra arrivi consecutivi.
        self._rate = positive_number(rate, 'rate')
        self._interval = positive_number(1 / self._rate, 'interarrivo medio')

    ### Parameters ###

    @property
    def rate(self) -> float:
        return self._rate

    ### Sampling ###

    def next_iat(self, now: float = 0.0) -> float:
        """Restituisce l'interarrivo fisso in secondi."""
        return self._interval


class PiecewiseArrivalProcess(ArrivalProcess):
    """
    Processo di arrivi a fasi temporali (tasso variabile a tratti su fasce `ArrivalPhase`).

    Compone un `ArrivalProcess` stazionario (`poisson`, `hyperexponential` o `deterministic`)
    per ciascuna fase, condividendo lo stesso stream PRNG su `streams`.
    Quando un interarrivo supera il confine della fase successiva, riparte esattamente
    dall'inizio della nuova fase con il processo della nuova fase.
    """

    def __init__(
        self,
        phases: Sequence[ArrivalPhase],
        *,
        distribution: ArrivalDistribution,
        scv: float | None,
        streams: RandomStreams,
        stream_id: str,
    ) -> None:
        # Valida distribuzione stazionaria e sequenza di fasi con start_s strettamente crescenti.
        resolved_distribution = enum_value(distribution, ArrivalDistribution, 'distribution')
        one_of(resolved_distribution, _PIECEWISE_DISTRIBUTIONS, 'distribution')
        validated = self._validate_phases(phases)

        # Fasi ordinate per start_s crescente: ciascuna fase resta attiva fino allo start_s della successiva.
        self._phases: tuple[_PhaseProcess, ...] = tuple(
            _PhaseProcess(
                start_s=phase.start_s,
                process=self._build_phase_process(phase.rate, resolved_distribution, scv, streams, stream_id),
            )
            for phase in validated
        )
        self._first_rate = validated[0].rate

    ### Parameters ###

    @property
    def rate(self) -> float:
        return self._first_rate

    ### Sampling ###

    def next_iat(self, now: float = 0.0) -> float:
        """Restituisce l'intervallo fino al prossimo arrivo rispettando le fasi temporali."""
        t = now
        idx = self._phase_index(t)

        # Se l'interarrivo supera il confine della fase successiva, riparte dal nuovo processo.
        while True:
            phase = self._phases[idx]
            dt = phase.process.next_iat(t)
            if idx + 1 < len(self._phases):
                next_start = self._phases[idx + 1].start_s
                if t + dt >= next_start:
                    t = next_start
                    idx += 1
                    continue
            return (t + dt) - now

    ### Internal helpers ###

    @staticmethod
    def _validate_phases(phases: Sequence[ArrivalPhase]) -> tuple[ArrivalPhase, ...]:
        """Valida che la sequenza di fasi non sia vuota e abbia start_s strettamente crescenti."""
        if not phases:
            raise ValueError('arrival_phases deve contenere almeno una fase')

        validated: list[ArrivalPhase] = []
        prev_start = -1.0
        for phase in phases:
            if not isinstance(phase, ArrivalPhase):
                raise ValueError('ogni fase di arrival_phases deve essere un ArrivalPhase')
            if phase.start_s <= prev_start:
                raise ValueError('arrival_phases deve avere valori start_s strettamente crescenti')
            validated.append(phase)
            prev_start = phase.start_s

        return tuple(validated)

    @staticmethod
    def _build_phase_process(
        rate: float,
        distribution: ArrivalDistribution,
        scv: float | None,
        streams: RandomStreams,
        stream_id: str,
    ) -> ArrivalProcess:
        """Costruisce il processo di arrivi stazionario per una singola fase."""
        if distribution is ArrivalDistribution.DETERMINISTIC:
            return DeterministicArrivalProcess(rate)
        if distribution is ArrivalDistribution.HYPEREXPONENTIAL:
            resolved_scv = 2.0 if scv is None else scv
            return HyperexponentialArrivalProcess(rate, resolved_scv, streams, stream_id=stream_id)
        if distribution is ArrivalDistribution.POISSON:
            return PoissonArrivalProcess(rate, streams, stream_id=stream_id)

        raise ValueError(f'Distribuzione arrivi non supportata: {distribution}')

    def _phase_index(self, t: float) -> int:
        """Restituisce l'indice della fase attiva all'istante t."""
        idx = 0
        for i, phase in enumerate(self._phases):
            if phase.start_s <= t:
                idx = i
            else:
                break
        return idx


class TraceArrivalProcess(ArrivalProcess):
    """
    Processo di arrivo guidato da una traccia esterna (CSV o JSONL, es. Azure Functions).

    Formati supportati:
      - CSV con intestazione: colonna `arrival_s` / `timestamp_s` / `time_s` (e opzionale
        colonna `function` per filtrare per nome funzione) oppure singola colonna numerica.
      - JSONL: oggetti con chiave `arrival_s` / `timestamp_s` / `time_s` (e opzionale `function`).

    Se la simulazione supera l'ultimo timestamp della traccia, la sequenza riparte ciclicamente.
    """

    def __init__(self, trace_path: str, *, function_name: str | None = None) -> None:
        # Carica e ordina i timestamp validi dalla traccia esterna.
        timestamps = self._load_timestamps(Path(trace_path), function_name)
        self._timestamps = tuple(timestamps)

        # Calcola la durata complessiva della traccia e inizializza il cursore ciclico.
        self._span_s = max(self._timestamps[-1] - self._timestamps[0], 1e-3)
        self._cursor = 0
        self._cycle = 0

    ### Parameters ###

    @property
    def rate(self) -> float:
        return len(self._timestamps) / self._span_s

    ### Sampling ###

    def next_iat(self, now: float = 0.0) -> float:
        """Restituisce l'intervallo fino al prossimo timestamp nella traccia."""
        n = len(self._timestamps)

        # Avanza il cursore ciclicamente fino al primo timestamp >= now.
        while True:
            t_target = self._timestamps[self._cursor] + self._cycle * self._span_s
            self._cursor += 1
            if self._cursor >= n:
                self._cursor = 0
                self._cycle += 1
            if t_target >= now:
                return max(0.0, t_target - now)

    ### Trace loading ###

    @classmethod
    def _load_timestamps(cls, path: Path, function_name: str | None) -> list[float]:
        """Valida l'esistenza del file, legge i timestamp in formato CSV/JSONL e li ordina."""
        if not path.is_file():
            raise ValueError(f'File traccia arrivi non trovato: {path}')

        if path.suffix.lower() == '.jsonl':
            timestamps = cls._read_jsonl(path, function_name)
        else:
            timestamps = cls._read_csv(path, function_name)

        if not timestamps:
            suffix = f' per la funzione {function_name!r}' if function_name else ''
            raise ValueError(f'Nessun timestamp valido trovato nella traccia {path}{suffix}')

        timestamps.sort()
        return timestamps

    @classmethod
    def _read_jsonl(cls, path: Path, function_name: str | None) -> list[float]:
        """Legge i timestamp da una traccia JSONL filtrando eventualmente per funzione."""
        timestamps: list[float] = []
        with path.open(encoding='utf-8') as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if function_name is not None and 'function' in obj and obj['function'] != function_name:
                    continue
                ts = cls._extract_timestamp(obj)
                if ts is not None:
                    timestamps.append(ts)
        return timestamps

    @classmethod
    def _read_csv(cls, path: Path, function_name: str | None) -> list[float]:
        """Legge i timestamp da una traccia CSV con o senza intestazione."""
        with path.open(encoding='utf-8', newline='') as fh:
            if cls._csv_has_header(fh):
                return cls._read_csv_with_header(fh, function_name)
            return cls._read_csv_column(fh)

    @staticmethod
    def _csv_has_header(fh: TextIO) -> bool:
        """Determina se la prima riga del CSV è un'intestazione non numerica."""
        sample = fh.readline()
        fh.seek(0)
        first_tok = sample.split(',')[0].strip()
        try:
            float(first_tok)
            return False
        except ValueError:
            return True

    @classmethod
    def _read_csv_with_header(cls, fh: TextIO, function_name: str | None) -> list[float]:
        """Estrae i timestamp da un CSV con intestazione filtrando per funzione se richiesta."""
        timestamps: list[float] = []
        for row in csv.DictReader(fh):
            if function_name is not None and row.get('function') and row['function'].strip() != function_name:
                continue
            ts = cls._extract_timestamp(row)
            if ts is not None:
                timestamps.append(ts)
        return timestamps

    @staticmethod
    def _read_csv_column(fh: TextIO) -> list[float]:
        """Estrae i timestamp dalla prima colonna di un CSV privo di intestazione."""
        timestamps: list[float] = []
        for raw_line in fh:
            tok = raw_line.strip().split(',')[0].strip()
            if tok:
                timestamps.append(float(tok))
        return timestamps

    @staticmethod
    def _extract_timestamp(record: Mapping[str, object]) -> float | None:
        """Estrae il primo campo timestamp valido tra le chiavi supportate."""
        for key in _TRACE_TIMESTAMP_KEYS:
            value = record.get(key)
            if value not in (None, ''):
                return float(value)
        return None


##################################
### Service time distributions ###
##################################

class ServiceTime(ABC):
    """Contratto comune per le distribuzioni delle durate di servizio."""

    @abstractmethod
    def sample(self) -> float:
        """Restituisce la durata di servizio in secondi, esclusa inizializzazione e attesa."""


class GammaServiceTime(ServiceTime):
    """
    Distribuzione Gamma delle durate di servizio parametrizzata da media e SCV (varianza / media**2).

    I parametri descrivono un profilo prestazionale: non derivano automaticamente
    da CPU demand, architettura o numero di invocazioni concorrenti.
    """

    def __init__(
        self, mean: float, scv: float, streams: RandomStreams, stream_id: str,
    ) -> None:
        # Parametri statistici e traduzione nei parametri (shape, scale) della Gamma.
        self._mean = positive_number(mean, 'mean')
        self._scv = positive_number(scv, 'scv')
        self._shape = positive_number(1 / self._scv, 'shape')
        self._scale = positive_number(self._mean * self._scv, 'scale')

        # Stream PRNG dedicato alle durate di servizio della funzione.
        self._rng = streams.stream(StreamKind.SERVICE, stream_id)

    ### Parameters ###

    @property
    def mean(self) -> float:
        return self._mean

    @property
    def scv(self) -> float:
        return self._scv

    ### Sampling ###

    def sample(self) -> float:
        """Campiona una durata di servizio secondo Gamma(shape, scale)."""
        return float(self._rng.gamma(shape=self._shape, scale=self._scale))


class DeterministicServiceTime(ServiceTime):
    """Durata di servizio deterministica e costante."""

    def __init__(self, mean: float) -> None:
        # Durata fissa di servizio in secondi.
        self._duration = positive_number(mean, 'mean')

    ### Parameters ###

    @property
    def mean(self) -> float:
        return self._duration

    ### Sampling ###

    def sample(self) -> float:
        """Restituisce la durata di servizio costante in secondi."""
        return self._duration
