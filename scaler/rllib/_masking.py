"""Mixin condiviso per i moduli PyTorch Ray RLlib con action masking su osservazioni Dict."""

from collections.abc import Mapping
from typing import Any

import torch
from gymnasium import spaces
from ray.rllib.core.columns import Columns
from ray.rllib.utils.torch_utils import FLOAT_MIN


############################
### Action masking mixin ###
############################

class _ActionMaskingRLModuleMixin:
    """Gestisce spazio osservazione `Dict`, separazione del batch e mascheramento dei tensori.

    Si aspetta uno spazio osservazione `gymnasium.spaces.Dict` con chiavi:
      - `'observations'`: Box(shape=(obs_dim,), dtype=float32)
      - `'action_mask'`: Box(0.0, 1.0, shape=(action_dim,), dtype=float32)
    """

    def __init__(
        self,
        *,
        observation_space: spaces.Space | None = None,
        action_space: spaces.Space | None = None,
        inference_only: bool | None = None,
        learner_only: bool = False,
        model_config: dict[str, Any] | None = None,
        catalog_class: Any = None,
        **kwargs: Any,
    ) -> None:
        if not isinstance(observation_space, spaces.Dict):
            raise ValueError(
                f'{type(self).__name__} richiede uno spazio osservazione gymnasium.spaces.Dict'
            )
        if 'observations' not in observation_space.spaces or 'action_mask' not in observation_space.spaces:
            raise ValueError("Lo spazio osservazione deve contenere le chiavi 'observations' e 'action_mask'")

        # Passa al catalogo RLlib il solo spazio 'observations' (Box) per costruire l'encoder MLP,
        # conservando lo spazio Dict completo da ripristinare al termine di setup().
        self._full_observation_space = observation_space
        super().__init__(
            observation_space=observation_space['observations'],
            action_space=action_space,
            inference_only=inference_only,
            learner_only=learner_only,
            model_config=model_config,
            catalog_class=catalog_class,
            **kwargs,
        )

    ### Lifecycle ###

    def setup(self) -> None:
        """Costruisce encoder e teste sul solo spazio 'observations' e ripristina lo spazio Dict."""
        super().setup()  # type: ignore[misc]
        self.observation_space = self._full_observation_space

    ### Batch and masking helpers ###

    @staticmethod
    def _split_batch(batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, Any]]:
        """Separa `action_mask` e restituisce una vista del batch con il solo tensore `observations`."""
        obs = batch[Columns.OBS]
        if not isinstance(obs, Mapping) or 'observations' not in obs or 'action_mask' not in obs:
            raise ValueError("Il batch deve contenere obs['observations'] e obs['action_mask']")

        action_mask = obs['action_mask']
        inner_batch = {**batch, Columns.OBS: obs['observations']}
        return action_mask, inner_batch

    @staticmethod
    def _mask_tensor(values: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        """Sostituisce con `FLOAT_MIN` le componenti corrispondenti ad azioni vietate dalla maschera."""
        mask = action_mask.to(device=values.device) > 0.5
        return torch.where(mask, values, torch.full_like(values, FLOAT_MIN))
