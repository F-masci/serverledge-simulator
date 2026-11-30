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
