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

from collections.abc import Mapping
from dataclasses import dataclass

from ._validation import nonnegative_number, positive_integer, positive_number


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
        if not self.hidden_sizes:
            raise ValueError('scaler.ddqn.hidden_sizes deve contenere almeno un layer')
        for size in self.hidden_sizes:
            positive_integer(size, 'scaler.ddqn.hidden_sizes')
        positive_number(self.learning_rate, 'scaler.ddqn.learning_rate')
        if nonnegative_number(self.gamma, 'scaler.ddqn.gamma') > 1.0:
            raise ValueError('scaler.ddqn.gamma deve essere in [0, 1]')
        positive_integer(self.buffer_size, 'scaler.ddqn.buffer_size')
        positive_integer(self.batch_size, 'scaler.ddqn.batch_size')
        if int(self.num_steps_sampled_before_learning_starts) < 0:
            raise ValueError('scaler.ddqn.num_steps_sampled_before_learning_starts deve essere >= 0')
        positive_integer(self.target_network_update_freq, 'scaler.ddqn.target_network_update_freq')
        if not (0.0 <= self.epsilon_end <= self.epsilon_start <= 1.0):
            raise ValueError('scaler.ddqn.epsilon_end e epsilon_start devono soddisfare 0 <= end <= start <= 1')
        for field_name in ('dueling', 'deterministic'):
            if not isinstance(getattr(self, field_name), bool):
                raise ValueError(f'scaler.ddqn.{field_name} deve essere un booleano')
        if self.checkpoint_path is not None and (
            not isinstance(self.checkpoint_path, str) or not self.checkpoint_path.strip()
        ):
            raise ValueError('scaler.ddqn.checkpoint_path deve essere una stringa non vuota')

    @classmethod
    def parse(cls, data: object, *, prefix: str = 'scaler.ddqn') -> 'DDQNConfig':
        """Parse della configurazione degli iperparametri Double DQN."""
        if data is None:
            return cls()
        allowed = {
            'hidden_sizes', 'learning_rate', 'gamma', 'buffer_size', 'batch_size',
            'num_steps_sampled_before_learning_starts', 'target_network_update_freq',
            'epsilon_start', 'epsilon_end', 'dueling', 'deterministic', 'checkpoint_path',
        }
        if not isinstance(data, Mapping) or data.keys() - allowed:
            raise ValueError(f'{prefix} ammette solo: {", ".join(sorted(allowed))}')
        raw_hidden = data.get('hidden_sizes', [128, 128])
        if not isinstance(raw_hidden, (list, tuple)) or not raw_hidden:
            raise ValueError(f'{prefix}.hidden_sizes deve essere una lista non vuota di interi positivi')
        hidden = tuple(positive_integer(h, f'{prefix}.hidden_sizes') for h in raw_hidden)
        raw_ckpt = data.get('checkpoint_path')
        return cls(
            hidden_sizes=hidden,
            learning_rate=positive_number(data.get('learning_rate', 5e-4), f'{prefix}.learning_rate'),
            gamma=nonnegative_number(data.get('gamma', 0.92), f'{prefix}.gamma'),
            buffer_size=positive_integer(data.get('buffer_size', 50000), f'{prefix}.buffer_size'),
            batch_size=positive_integer(data.get('batch_size', 128), f'{prefix}.batch_size'),
            num_steps_sampled_before_learning_starts=int(
                data.get('num_steps_sampled_before_learning_starts', 500)
            ),
            target_network_update_freq=positive_integer(
                data.get('target_network_update_freq', 250), f'{prefix}.target_network_update_freq'
            ),
            epsilon_start=float(data.get('epsilon_start', 1.0)),
            epsilon_end=float(data.get('epsilon_end', 0.05)),
            dueling=data.get('dueling', True),
            deterministic=data.get('deterministic', True),
            checkpoint_path=raw_ckpt if raw_ckpt is not None else None,
        )
