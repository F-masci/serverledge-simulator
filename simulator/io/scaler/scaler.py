"""Configurazione complessiva dello scaler regionale.

Esempio TOML nello scenario (globale `[scaler]` o per regione `[regions.<nome>.scaler]`):

    [regions.edge.scaler]
    mode = "PPO"             # opzionale (default: "None" se omesso, "PPO" nella tabella | "DDQN" | "Rainbow")
    interval_s = 5.0         # opzionale (default: 5.0 s, intervallo Delta)
    history_length = 1       # opzionale (default: 1, passi impilati nell'osservazione)

    # Sottosezioni opzionali:
    # [regions.edge.scaler.reward]       (vedi scaler/config/reward.py)
    # [regions.edge.scaler.ppo]          (vedi scaler/config/ppo.py)
    # [regions.edge.scaler.default_ring] (vedi simulator/io/scaler/ring.py)
"""

from dataclasses import dataclass, field
from enum import StrEnum

from scaler.config import DDQNConfig, PPOConfig, RewardConfig
from simulator.utils.validation import (
    enum_value,
    finite_number,
    optional_value,
    positive_integer,
    positive_number,
    string_sequence,
    validate_mapping,
)

from .ring import RingScalingConfig

# Campi opzionali ammessi nella sezione [scaler] o [regions.<nome>.scaler].
_OPTIONAL_FIELDS = (
    'mode', 'interval_s', 'history_length', 'max_scale_step',
    'scale_out_threshold', 'scale_in_threshold', 'scale_in_stabilization_steps',
    'rings', 'reward', 'ppo', 'ddqn', 'default_ring',
)


###################
### Scaler mode ###
###################

class ScalerMode(StrEnum):
    """Algoritmi di autoscaling selezionabili per una regione."""

    NONE = 'None'            # Autoscaling disabilitato (topologia statica, nessuna metrica scaler).
    HOLD = 'Hold'            # Topologia statica (solo HOLD) con contabilizzazione di energia, D_t e reward.
    THRESHOLD = 'Threshold'  # Baseline deterministica a soglie di utilizzazione.
    PPO = 'PPO'              # Proximal Policy Optimization (Ray RLlib).
    DDQN = 'DDQN'            # Double DQN (Ray RLlib).
    RAINBOW = 'Rainbow'      # Rainbow DQN (non ancora implementato).


############################
### Scaler configuration ###
############################

@dataclass(frozen=True)
class ScalerConfig:
    """Configurazione completa dello scaler di una regione."""

    mode: ScalerMode = ScalerMode.NONE
    interval_s: float = 5.0
    history_length: int = 1
    max_scale_step: int = 1
    scale_out_threshold: float = 0.75
    scale_in_threshold: float = 0.25
    scale_in_stabilization_steps: int = 3
    rings: tuple[str, ...] | None = None
    reward: RewardConfig = field(default_factory=RewardConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    ddqn: DDQNConfig = field(default_factory=DDQNConfig)
    default_ring: RingScalingConfig = field(default_factory=RingScalingConfig)

    def __post_init__(self) -> None:
        """Valida modalità, cadenza decisionale, soglie e lista dei ring controllati."""
        if not isinstance(self.mode, ScalerMode):
            choices = ', '.join(ScalerMode)
            raise ValueError(f'scaler.mode deve essere uno tra {choices}')

        positive_number(self.interval_s, 'scaler.interval_s')
        positive_integer(self.history_length, 'scaler.history_length')
        positive_integer(self.max_scale_step, 'scaler.max_scale_step')
        positive_integer(self.scale_in_stabilization_steps, 'scaler.scale_in_stabilization_steps')

        if self.rings is not None:
            string_sequence(self.rings, 'scaler.rings', allow_tuple=True)

    ### Properties ###

    @property
    def is_enabled(self) -> bool:
        """Indica se lo scaler è attivo per la regione."""
        return self.mode is not ScalerMode.NONE

    ### Parsing ###

    @classmethod
    def parse(cls, data: object, *, prefix: str = 'scaler') -> 'ScalerConfig':
        """Parse e validazione della sezione scaler dello scenario o di una regione."""
        if data is None:
            return cls()
        if isinstance(data, cls):
            return data

        # Supporta la forma abbreviata `scaler = "PPO"` con soli default.
        if isinstance(data, str):
            return cls(mode=enum_value(data, ScalerMode, prefix))

        # Verifica la struttura della tabella e le chiavi ammesse.
        table = validate_mapping(data, prefix, optional=_OPTIONAL_FIELDS)

        # Estrae modalità e sottoinsieme opzionale di ring controllati.
        mode = enum_value(table.get('mode', ScalerMode.PPO), ScalerMode, f'{prefix}.mode')
        parsed_rings = optional_value(table.get('rings'), cls._parse_rings, f'{prefix}.rings')

        return cls(
            mode=mode,
            interval_s=positive_number(table.get('interval_s', 5.0), f'{prefix}.interval_s'),
            history_length=positive_integer(table.get('history_length', 1), f'{prefix}.history_length'),
            max_scale_step=positive_integer(table.get('max_scale_step', 1), f'{prefix}.max_scale_step'),
            scale_out_threshold=finite_number(
                table.get('scale_out_threshold', 0.75), f'{prefix}.scale_out_threshold',
            ),
            scale_in_threshold=finite_number(
                table.get('scale_in_threshold', 0.25), f'{prefix}.scale_in_threshold',
            ),
            scale_in_stabilization_steps=positive_integer(
                table.get('scale_in_stabilization_steps', 3),
                f'{prefix}.scale_in_stabilization_steps',
            ),
            rings=parsed_rings,
            reward=RewardConfig.parse(table.get('reward'), prefix=f'{prefix}.reward'),
            ppo=PPOConfig.parse(table.get('ppo'), prefix=f'{prefix}.ppo'),
            ddqn=DDQNConfig.parse(table.get('ddqn'), prefix=f'{prefix}.ddqn'),
            default_ring=RingScalingConfig.parse(table.get('default_ring'), prefix=f'{prefix}.default_ring'),
        )

    ### Validation helpers ###

    @staticmethod
    def _parse_rings(raw_rings: object, name: str) -> tuple[str, ...]:
        """Valida la lista o tupla non vuota di identificativi di ring."""
        return string_sequence(raw_rings, name, allow_tuple=True)
