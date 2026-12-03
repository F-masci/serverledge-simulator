"""Base condivisa per i wrapper di inferenza PyTorch RLlib e caricamento checkpoint."""

import sys
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from ray.rllib.core.rl_module.rl_module import RLModule, RLModuleSpec

from ..contracts import ScalingPolicy


##########################
### Checkpoint loading ###
##########################

def load_rllib_module(checkpoint_path: str | Path) -> RLModule:
    """Carica un RLModule da un checkpoint di algoritmo RLlib o direttamente dalla directory modulo."""
    # Registra alias dei vecchi percorsi modulo per compatibilità con checkpoint serializzati prima del refactor.
    from . import ddqn, ppo

    sys.modules.setdefault('scaler.rllib.module', ppo)
    sys.modules.setdefault('scaler.rllib.dqn_module', ddqn)

    path = Path(checkpoint_path).resolve()

    # Supporta sia un checkpoint completo di Algorithm RLlib sia la directory diretta del singolo RLModule.
    nested = path / 'learner_group' / 'learner' / 'rl_module' / 'default_policy'
    target = nested if nested.exists() else path
    return RLModule.from_checkpoint(target)


#############################
### Base inference policy ###
#############################

class _RLlibInferencePolicy(ScalingPolicy):
    """Base condivisa per i wrapper di inferenza PyTorch su moduli RLlib con action masking."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        *,
        module_class: type[RLModule],
        model_config: DefaultModelConfig,
        checkpoint_path: str | None = None,
        module: RLModule | None = None,
        seed: int | None = None,
    ) -> None:
        self._obs_dim = obs_dim
        self._action_dim = action_dim
        self._module = self._resolve_module(
            obs_dim,
            action_dim,
            module_class=module_class,
            model_config=model_config,
            checkpoint_path=checkpoint_path,
            module=module,
            seed=seed,
        )
        self._module.eval()

    ### Properties ###

    @property
    def obs_dim(self) -> int:
        """Dimensione del vettore di osservazione atteso dal modulo."""
        return self._obs_dim

    @property
    def action_dim(self) -> int:
        """Dimensione dello spazio discreto delle azioni."""
        return self._action_dim

    @property
    def module(self) -> RLModule:
        """Modulo PyTorch RLlib sottostante usato per l'inferenza."""
        return self._module

    ### Persistence ###

    def save(self, path: str | Path) -> Path:
        """Salva il modulo RLlib su disco nel formato nativo di checkpoint RLlib."""
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        self._module.save_to_path(target)
        return target

    ### Helpers ###

    @staticmethod
    def _resolve_module(
        obs_dim: int,
        action_dim: int,
        *,
        module_class: type[RLModule],
        model_config: DefaultModelConfig,
        checkpoint_path: str | None,
        module: RLModule | None,
        seed: int | None,
    ) -> RLModule:
        """Riusa un modulo già istanziato, lo carica da checkpoint oppure ne costruisce uno nuovo."""
        if module is not None:
            return module
        if checkpoint_path is not None:
            return load_rllib_module(checkpoint_path)

        if seed is not None:
            torch.manual_seed(seed)

        obs_space = spaces.Dict({
            'observations': spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32),
            'action_mask': spaces.Box(low=0.0, high=1.0, shape=(action_dim,), dtype=np.float32),
        })
        spec = RLModuleSpec(
            module_class=module_class,
            observation_space=obs_space,
            action_space=spaces.Discrete(action_dim),
            model_config=model_config,
        )
        return spec.build()

    @staticmethod
    def _prepare_inference_batch(
        obs: np.ndarray, action_mask: np.ndarray,
    ) -> tuple[dict[str, dict[str, torch.Tensor]], np.ndarray]:
        """Valida la maschera e converte osservazione e maschera in un batch PyTorch di dimensione 1."""
        mask_arr = np.asarray(action_mask, dtype=bool)
        if not np.any(mask_arr):
            raise ValueError('Nessuna azione ammissibile nella maschera')

        obs_t = torch.as_tensor(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
        mask_t = torch.as_tensor(mask_arr.astype(np.float32)).unsqueeze(0)
        batch = {Columns.OBS: {'observations': obs_t, 'action_mask': mask_t}}
        return batch, mask_arr
