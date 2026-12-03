"""Iperparametri dell'agente PPO (Ray RLlib).

Esempio TOML nello scenario (tutti i parametri sono opzionali):

    [regions.edge.scaler.ppo]
    hidden_sizes = [64, 64]                # opzionale (default: [64, 64])
    learning_rate = 0.0003                 # opzionale (default: 3e-4)
    gamma = 0.99                           # opzionale (default: 0.99, in [0, 1])
    gae_lambda = 0.95                      # opzionale (default: 0.95, in [0, 1])
    clip_epsilon = 0.2                     # opzionale (default: 0.2)
    value_coef = 0.5                       # opzionale (default: 0.5)
    entropy_coef = 0.01                    # opzionale (default: 0.01)
    max_grad_norm = 0.5                    # opzionale (default: 0.5)
    rollout_steps = 200                    # opzionale (default: 64, batch per iterazione RLlib)
    ppo_epochs = 4                         # opzionale (default: 4)
    minibatch_size = 50                    # opzionale (default: 16)
    normalize_advantages = true            # opzionale (default: true)
    training = true                        # opzionale (default: true)
    deterministic = false                  # opzionale (default: false; true in valutazione)
    checkpoint_path = "checkpoints/ppo_edge"  # opzionale (default: None, carica pesi addestrati)
"""

from dataclasses import dataclass

from ._validation import (
    boolean,
    nonempty_string,
    nonnegative_number,
    optional_value,
    positive_integer,
    positive_integer_sequence,
    positive_number,
    probability,
    validate_mapping,
)

# Prefisso canonico e campi opzionali ammessi nella sezione [*.ppo].
_PREFIX = 'scaler.ppo'
_OPTIONAL_FIELDS = (
    'hidden_sizes', 'learning_rate', 'gamma', 'gae_lambda', 'clip_epsilon',
    'value_coef', 'entropy_coef', 'max_grad_norm', 'rollout_steps',
    'ppo_epochs', 'minibatch_size', 'normalize_advantages', 'training',
    'deterministic', 'checkpoint_path',
)


#########################
### PPO configuration ###
#########################

@dataclass(frozen=True)
class PPOConfig:
    """Iperparametri dell'agente PPO (Ray RLlib)."""

    hidden_sizes: tuple[int, ...] = (64, 64)
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    rollout_steps: int = 64
    ppo_epochs: int = 4
    minibatch_size: int = 16
    normalize_advantages: bool = True
    training: bool = True
    deterministic: bool = False
    checkpoint_path: str | None = None

    def __post_init__(self) -> None:
        """Valida e normalizza architettura di rete, iperparametri PPO e opzioni di esecuzione."""
        self._validate_network_and_optimization()
        self._validate_rollout_and_runtime()

    ### Parsing ###

    @classmethod
    def parse(cls, data: object, *, prefix: str = _PREFIX) -> 'PPOConfig':
        """Parse e validazione della configurazione degli iperparametri PPO."""
        if data is None:
            return cls()

        # Verifica la struttura della tabella e le chiavi ammesse; la validazione dei valori avviene in __post_init__.
        table = validate_mapping(data, prefix, optional=_OPTIONAL_FIELDS)
        try:
            return cls(**table)  # type: ignore[arg-type]
        except ValueError as error:
            if prefix != _PREFIX:
                raise ValueError(str(error).replace(_PREFIX, prefix, 1)) from error
            raise

    ### Validation helpers ###

    def _validate_network_and_optimization(self) -> None:
        """Verifica e normalizza la topologia della rete e i parametri di ottimizzazione PPO."""
        object.__setattr__(
            self,
            'hidden_sizes',
            positive_integer_sequence(self.hidden_sizes, f'{_PREFIX}.hidden_sizes', allow_tuple=True),
        )
        object.__setattr__(self, 'learning_rate', positive_number(self.learning_rate, f'{_PREFIX}.learning_rate'))
        object.__setattr__(self, 'gamma', probability(self.gamma, f'{_PREFIX}.gamma', upper_inclusive=True))
        object.__setattr__(
            self, 'gae_lambda', probability(self.gae_lambda, f'{_PREFIX}.gae_lambda', upper_inclusive=True),
        )
        object.__setattr__(self, 'clip_epsilon', positive_number(self.clip_epsilon, f'{_PREFIX}.clip_epsilon'))
        object.__setattr__(self, 'value_coef', nonnegative_number(self.value_coef, f'{_PREFIX}.value_coef'))
        object.__setattr__(self, 'entropy_coef', nonnegative_number(self.entropy_coef, f'{_PREFIX}.entropy_coef'))
        object.__setattr__(self, 'max_grad_norm', positive_number(self.max_grad_norm, f'{_PREFIX}.max_grad_norm'))

    def _validate_rollout_and_runtime(self) -> None:
        """Verifica e normalizza i parametri di rollout, i flag booleani e il percorso di checkpoint."""
        object.__setattr__(self, 'rollout_steps', positive_integer(self.rollout_steps, f'{_PREFIX}.rollout_steps'))
        object.__setattr__(self, 'ppo_epochs', positive_integer(self.ppo_epochs, f'{_PREFIX}.ppo_epochs'))
        object.__setattr__(self, 'minibatch_size', positive_integer(self.minibatch_size, f'{_PREFIX}.minibatch_size'))
        object.__setattr__(
            self, 'normalize_advantages', boolean(self.normalize_advantages, f'{_PREFIX}.normalize_advantages'),
        )
        object.__setattr__(self, 'training', boolean(self.training, f'{_PREFIX}.training'))
        object.__setattr__(self, 'deterministic', boolean(self.deterministic, f'{_PREFIX}.deterministic'))
        object.__setattr__(
            self,
            'checkpoint_path',
            optional_value(self.checkpoint_path, nonempty_string, f'{_PREFIX}.checkpoint_path'),
        )
