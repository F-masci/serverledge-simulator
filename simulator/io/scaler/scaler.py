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

# Prefisso canonico e campi opzionali ammessi nella sezione [scaler] o [regions.<nome>.scaler].
_PREFIX = 'scaler'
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
        """Valida e normalizza modalità, cadenza decisionale, soglie e lista dei ring controllati."""
        if not isinstance(self.mode, ScalerMode):
            choices = ', '.join(ScalerMode)
            raise ValueError(f'{_PREFIX}.mode deve essere uno tra {choices}')

        object.__setattr__(self, 'interval_s', positive_number(self.interval_s, f'{_PREFIX}.interval_s'))
        object.__setattr__(self, 'history_length', positive_integer(self.history_length, f'{_PREFIX}.history_length'))
        object.__setattr__(self, 'max_scale_step', positive_integer(self.max_scale_step, f'{_PREFIX}.max_scale_step'))
        object.__setattr__(
            self, 'scale_out_threshold', finite_number(self.scale_out_threshold, f'{_PREFIX}.scale_out_threshold'),
        )
        object.__setattr__(
            self, 'scale_in_threshold', finite_number(self.scale_in_threshold, f'{_PREFIX}.scale_in_threshold'),
        )
        object.__setattr__(
            self,
            'scale_in_stabilization_steps',
            positive_integer(self.scale_in_stabilization_steps, f'{_PREFIX}.scale_in_stabilization_steps'),
        )
        object.__setattr__(self, 'rings', optional_value(self.rings, self._parse_rings, f'{_PREFIX}.rings'))

    ### Properties ###

    @property
    def is_enabled(self) -> bool:
        """Indica se lo scaler è attivo per la regione."""
        return self.mode is not ScalerMode.NONE

    ### Parsing ###

    @classmethod
    def parse(cls, data: object, *, prefix: str = _PREFIX) -> 'ScalerConfig':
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

        # Risolve modalità e sotto-configurazioni; i campi scalari sono validati in __post_init__.
        fields: dict[str, object] = dict(table)
        fields['mode'] = enum_value(fields.get('mode', ScalerMode.PPO), ScalerMode, f'{prefix}.mode')
        fields['reward'] = RewardConfig.parse(fields.get('reward'), prefix=f'{prefix}.reward')
        fields['ppo'] = PPOConfig.parse(fields.get('ppo'), prefix=f'{prefix}.ppo')
        fields['ddqn'] = DDQNConfig.parse(fields.get('ddqn'), prefix=f'{prefix}.ddqn')
        fields['default_ring'] = RingScalingConfig.parse(
            fields.get('default_ring'), prefix=f'{prefix}.default_ring',
        )

        try:
            return cls(**fields)  # type: ignore[arg-type]
        except ValueError as error:
            if prefix != _PREFIX:
                raise ValueError(str(error).replace(_PREFIX, prefix, 1)) from error
            raise

    ### Validation helpers ###

    @staticmethod
    def _parse_rings(raw_rings: object, name: str) -> tuple[str, ...]:
        """Valida la lista o tupla non vuota di identificativi di ring."""
        return string_sequence(raw_rings, name, allow_tuple=True)
