"""Distribuzioni degli interarrivi e delle durate di servizio, separate dalle funzioni."""

from abc import ABC, abstractmethod
from math import sqrt

from simulator.utils.validation import nonnegative_number, positive_number

from .streams import RandomStreams, StreamKind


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
    modellando carichi serverless a raffiche (bursty).
    """

    def __init__(
        self, rate: float, scv: float, streams: RandomStreams, stream_id: str,
    ) -> None:
        self._rate = positive_number(rate, 'rate')
        if scv <= 1.0:
            raise ValueError('arrival_scv per distribuzione hyperexponential deve essere > 1.0')
        self._scv = float(scv)
        # Parametrizzazione H2 a medie bilanciate: p1/mu1 = p2/mu2 = 1/(2*rate).
        self._p1 = 0.5 * (1.0 + sqrt((self._scv - 1.0) / (self._scv + 1.0)))
        self._scale1 = 1.0 / (2.0 * self._p1 * self._rate)
        self._scale2 = 1.0 / (2.0 * (1.0 - self._p1) * self._rate)
        self._rng = streams.stream(StreamKind.ARRIVAL, stream_id)

    @property
    def rate(self) -> float:
        return self._rate

    @property
    def scv(self) -> float:
        return self._scv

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
    Processo di arrivi a fasi temporali (tasso variabile a tratti su fasce `start_s`).

    Supporta distribuzione `poisson`, `hyperexponential` (H2 con `scv > 1`) e `deterministic`.
    Quando un interarrivo supera il confine della fase successiva, riparte esattamente
    dall'inizio della nuova fase con il nuovo tasso (esatto per Poisson non omogeneo ed
    evita che fasi lente saltino fasi di picco).
    """

    def __init__(
        self,
        phases: tuple[tuple[float, float], ...],
        *,
        distribution: str,
        scv: float | None,
        streams: RandomStreams,
        stream_id: str,
    ) -> None:
        if not phases:
            raise ValueError('arrival_phases deve contenere almeno una fase')
        validated: list[tuple[float, float]] = []
        prev_start = -1.0
        for start_s, rate in phases:
            s = nonnegative_number(start_s, 'arrival_phases.start_s')
            r = positive_number(rate, 'arrival_phases.rate')
            if s <= prev_start:
                raise ValueError('arrival_phases deve avere valori start_s strettamente crescenti')
            validated.append((s, r))
            prev_start = s
        self._phases = tuple(validated)
        self._distribution = distribution
        if distribution == 'hyperexponential':
            resolved_scv = 2.0 if scv is None else float(scv)
            if resolved_scv <= 1.0:
                raise ValueError('arrival_scv per distribuzione hyperexponential deve essere > 1.0')
            self._p1 = 0.5 * (1.0 + sqrt((resolved_scv - 1.0) / (resolved_scv + 1.0)))
        else:
            self._p1 = 0.5
        self._rng = streams.stream(StreamKind.ARRIVAL, stream_id)

    @property
    def rate(self) -> float:
        return self._phases[0][1]

    def _phase_index(self, t: float) -> int:
        idx = 0
        for i, (start_s, _) in enumerate(self._phases):
            if start_s <= t:
                idx = i
            else:
                break
        return idx

    def _sample_for_rate(self, rate: float) -> float:
        if self._distribution == 'deterministic':
            return 1.0 / rate
        if self._distribution == 'hyperexponential':
            if self._rng.random() < self._p1:
                scale = 1.0 / (2.0 * self._p1 * rate)
            else:
                scale = 1.0 / (2.0 * (1.0 - self._p1) * rate)
            return float(self._rng.exponential(scale))
        return float(self._rng.exponential(1.0 / rate))

    def next_iat(self, now: float = 0.0) -> float:
        """Restituisce l'intervallo fino al prossimo arrivo rispettando le fasi temporali."""
        t = now
        idx = self._phase_index(t)
        while True:
            _, rate = self._phases[idx]
            dt = self._sample_for_rate(rate)
            if idx + 1 < len(self._phases):
                next_start = self._phases[idx + 1][0]
                if t + dt >= next_start:
                    t = next_start
                    idx += 1
                    continue
            return (t + dt) - now


class TraceArrivalProcess(ArrivalProcess):
    """Processo di arrivo guidato da una traccia esterna (CSV o JSONL, es. Azure Functions).

    Formati supportati:
      - CSV con intestazione: colonna `arrival_s` / `timestamp_s` / `time_s` (e opzionale
        colonna `function` per filtrare per nome funzione) oppure singola colonna numerica.
      - JSONL: oggetti con chiave `arrival_s` / `timestamp_s` / `time_s` (e opzionale `function`).

    Se la simulazione supera l'ultimo timestamp della traccia, la sequenza riparte ciclicamente.
    """

    def __init__(self, trace_path: str, *, function_name: str | None = None) -> None:
        import csv
        import json
        from pathlib import Path

        path = Path(trace_path)
        if not path.is_file():
            raise ValueError(f'File traccia arrivi non trovato: {trace_path}')

        timestamps: list[float] = []
        suffix = path.suffix.lower()
        if suffix == '.jsonl':
            with path.open(encoding='utf-8') as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if function_name is not None and 'function' in obj and obj['function'] != function_name:
                        continue
                    for key in ('arrival_s', 'timestamp_s', 'time_s'):
                        if key in obj:
                            timestamps.append(float(obj[key]))
                            break
        else:
            with path.open(encoding='utf-8', newline='') as fh:
                sample = fh.readline()
                fh.seek(0)
                first_tok = sample.split(',')[0].strip()
                has_header = False
                try:
                    float(first_tok)
                except ValueError:
                    has_header = True

                if has_header:
                    reader = csv.DictReader(fh)
                    for row in reader:
                        if function_name is not None and 'function' in row and row['function'] and row['function'].strip() != function_name:
                            continue
                        for key in ('arrival_s', 'timestamp_s', 'time_s'):
                            if key in row and row[key] not in (None, ''):
                                timestamps.append(float(row[key]))
                                break
                else:
                    for raw_line in fh:
                        tok = raw_line.strip().split(',')[0].strip()
                        if tok:
                            timestamps.append(float(tok))

        if not timestamps:
            raise ValueError(
                f'Nessun timestamp valido trovato nella traccia {trace_path}'
                + (f' per la funzione {function_name!r}' if function_name else '')
            )
        timestamps.sort()
        self._timestamps = tuple(timestamps)
        self._span_s = max(self._timestamps[-1] - self._timestamps[0], 1e-3)
        self._cursor = 0
        self._cycle = 0

    @property
    def rate(self) -> float:
        return len(self._timestamps) / self._span_s

    def next_iat(self, now: float = 0.0) -> float:
        """Restituisce l'intervallo fino al prossimo timestamp nella traccia."""
        n = len(self._timestamps)
        while True:
            t_target = self._timestamps[self._cursor] + self._cycle * self._span_s
            self._cursor += 1
            if self._cursor >= n:
                self._cursor = 0
                self._cycle += 1
            if t_target >= now:
                return max(0.0, t_target - now)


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
