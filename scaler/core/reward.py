"""Calcolo della reward a due termini della rev-1."""

from dataclasses import dataclass

from ..config import RewardConfig
from ..contracts import ZoneObservation


########################
### Reward breakdown ###
########################

@dataclass(frozen=True)
class RewardBreakdown:
    """Scomposizione della reward a due termini per l'intervallo concluso."""

    k_cost: float
    d_cost_req_s: float
    reward: float


#########################
### Reward calculator ###
#########################

class RewardCalculator:
    """Calcola la reward a due termini: r_t = -[w_K * K_t / K_ref + w_T * D_t / D_ref]."""

    def __init__(self, config: RewardConfig) -> None:
        self._config = config

    ### Properties ###

    @property
    def config(self) -> RewardConfig:
        """Configurazione dei pesi e delle scale di riferimento della reward."""
        return self._config

    ### Computation ###

    def compute(self, observation: ZoneObservation) -> RewardBreakdown:
        """Calcola K_t, D_t e reward scalare da una ZoneObservation."""
        # Calcola il costo energetico/allocazione K_t e il costo temporale D_t.
        k_cost = observation.interval_energy_kwh + observation.interval_allocation_cost
        d_cost = observation.interval_wait_req_s + observation.interval_rejection_penalty_req_s

        # Calcola la reward scalare normalizzata sui riferimenti configurati.
        cfg = self._config
        reward = -(cfg.w_k * (k_cost / cfg.k_ref) + cfg.w_t * (d_cost / cfg.d_ref))

        return RewardBreakdown(k_cost=k_cost, d_cost_req_s=d_cost, reward=reward)
