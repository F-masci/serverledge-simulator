"""Iperparametri dell'agente Double DQN (Ray RLlib).

Esempio TOML nello scenario (tutti i parametri sono opzionali):

    [regions.edge.scaler.ddqn]
    hidden_sizes = [128, 128]                  # opzionale (default: [128, 128])
    learning_rate = 0.0005                     # opzionale (default: 5e-4)
    gamma = 0.92                               # opzionale (default: 0.92, in [0, 1])
    buffer_size = 50000                        # opzionale (default: 50000)
    batch_size = 128                           # opzionale (default: 128)
    num_steps_sampled_before_learning_starts = 500  # opzionale (default: 500)
    target_network_update_freq = 250           # opzionale (default: 250)
    epsilon_start = 1.0                        # opzionale (default: 1.0)
    epsilon_end = 0.05                         # opzionale (default: 0.05)
    dueling = true                             # opzionale (default: true)
    deterministic = true                       # opzionale (default: true)
    checkpoint_path = "checkpoints/ddqn_training"  # opzionale (default: None)
"""

from dataclasses import dataclass

from ._validation import (
    boolean,
    nonempty_string,
    nonnegative_integer,
    optional_value,
    positive_integer,
    positive_integer_sequence,
    positive_number,
    probability,
    validate_mapping,
)

# Prefisso canonico e campi opzionali ammessi nella sezione [*.ddqn].
_PREFIX = 'scaler.ddqn'
_OPTIONAL_FIELDS = (
    'hidden_sizes', 'learning_rate', 'gamma', 'buffer_size', 'batch_size',
    'num_steps_sampled_before_learning_starts', 'target_network_update_freq',
    'epsilon_start', 'epsilon_end', 'dueling', 'deterministic', 'checkpoint_path',
)


##########################
### DDQN configuration ###
##########################

@dataclass(frozen=True)
class DDQNConfig:
    """Iperparametri dell'agente Double DQN (Ray RLlib)."""

    hidden_sizes: tuple[int, ...] = (128, 128)
    learning_rate: float = 5e-4
    gamma: float = 0.92
    buffer_size: int = 50000
    batch_size: int = 128
    num_steps_sampled_before_learning_starts: int = 500
    target_network_update_freq: int = 250
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    dueling: bool = True
    deterministic: bool = True
    checkpoint_path: str | None = None

    def __post_init__(self) -> None:
        """Valida e normalizza architettura di rete, replay buffer, esplorazione e opzioni di esecuzione."""
        self._validate_network_and_replay()
        self._validate_exploration_and_runtime()

    ### Parsing ###

    @classmethod
    def parse(cls, data: object, *, prefix: str = _PREFIX) -> 'DDQNConfig':
        """Parse e validazione della configurazione degli iperparametri Double DQN."""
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

    def _validate_network_and_replay(self) -> None:
        """Verifica e normalizza la topologia della rete e i parametri di replay buffer e aggiornamento target."""
        object.__setattr__(
            self,
            'hidden_sizes',
            positive_integer_sequence(self.hidden_sizes, f'{_PREFIX}.hidden_sizes', allow_tuple=True),
        )
        object.__setattr__(self, 'learning_rate', positive_number(self.learning_rate, f'{_PREFIX}.learning_rate'))
        object.__setattr__(self, 'gamma', probability(self.gamma, f'{_PREFIX}.gamma', upper_inclusive=True))
        object.__setattr__(self, 'buffer_size', positive_integer(self.buffer_size, f'{_PREFIX}.buffer_size'))
        object.__setattr__(self, 'batch_size', positive_integer(self.batch_size, f'{_PREFIX}.batch_size'))
        object.__setattr__(
            self,
            'num_steps_sampled_before_learning_starts',
            nonnegative_integer(
                self.num_steps_sampled_before_learning_starts,
                f'{_PREFIX}.num_steps_sampled_before_learning_starts',
            ),
        )
        object.__setattr__(
            self,
            'target_network_update_freq',
            positive_integer(self.target_network_update_freq, f'{_PREFIX}.target_network_update_freq'),
        )

    def _validate_exploration_and_runtime(self) -> None:
        """Verifica e normalizza i parametri epsilon-greedy, i flag booleani e il percorso di checkpoint."""
        epsilon_start = probability(self.epsilon_start, f'{_PREFIX}.epsilon_start', upper_inclusive=True)
        epsilon_end = probability(self.epsilon_end, f'{_PREFIX}.epsilon_end', upper_inclusive=True)
        if epsilon_end > epsilon_start:
            raise ValueError(f'{_PREFIX}.epsilon_end non può superare epsilon_start')

        object.__setattr__(self, 'epsilon_start', epsilon_start)
        object.__setattr__(self, 'epsilon_end', epsilon_end)
        object.__setattr__(self, 'dueling', boolean(self.dueling, f'{_PREFIX}.dueling'))
        object.__setattr__(self, 'deterministic', boolean(self.deterministic, f'{_PREFIX}.deterministic'))
        object.__setattr__(
            self,
            'checkpoint_path',
            optional_value(self.checkpoint_path, nonempty_string, f'{_PREFIX}.checkpoint_path'),
        )
