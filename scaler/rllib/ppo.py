"""Modulo PyTorch e wrapper di inferenza Ray RLlib per PPO con action masking."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from ray.rllib.algorithms.ppo.torch.default_ppo_torch_rl_module import DefaultPPOTorchRLModule
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from ray.rllib.core.rl_module.rl_module import RLModule
from ray.rllib.utils.annotations import override

from ..config import PPOConfig
from ._masking import _ActionMaskingRLModuleMixin
from ._policy import _RLlibInferencePolicy


#################################
### PPO action-masking module ###
#################################

class ActionMaskingPPOTorchRLModule(_ActionMaskingRLModuleMixin, DefaultPPOTorchRLModule):
    """Modulo PyTorch RLlib per PPO con action masking su spazio osservazione Dict."""

    ### Forward passes ###

    @override(DefaultPPOTorchRLModule)
    def _forward_inference(self, batch: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Forward di inferenza con mascheramento dei logit delle azioni non ammissibili."""
        return self._forward_masked(super()._forward_inference, batch, **kwargs)

    @override(DefaultPPOTorchRLModule)
    def _forward_exploration(self, batch: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Forward di esplorazione con mascheramento dei logit delle azioni non ammissibili."""
        return self._forward_masked(super()._forward_exploration, batch, **kwargs)

    @override(DefaultPPOTorchRLModule)
    def _forward_train(self, batch: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Forward di training con mascheramento dei logit per coerenza di log-prob ed entropia."""
        return self._forward_masked(super()._forward_train, batch, **kwargs)

    @override(DefaultPPOTorchRLModule)
    def compute_values(self, batch: dict[str, Any], embeddings: Any = None) -> torch.Tensor:
        """Calcola la stima della value function estraendo 'observations' se il batch è un Dict."""
        # RLlib può invocare compute_values sia sul batch Dict originale sia su tensori già spacchettati.
        inner = self._split_batch(batch)[1] if isinstance(batch[Columns.OBS], Mapping) else batch
        return super().compute_values(inner, embeddings)

    ### Helpers ###

    def _forward_masked(self, forward_fn: Any, batch: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Esegue il forward PPO sul solo tensore `observations` e maschera i logit in uscita."""
        action_mask, inner = self._split_batch(batch)
        outs = forward_fn(inner, **kwargs)
        outs[Columns.ACTION_DIST_INPUTS] = self._mask_tensor(outs[Columns.ACTION_DIST_INPUTS], action_mask)
        return outs


########################
### RLlib PPO policy ###
########################

class RLlibPPOPolicy(_RLlibInferencePolicy):
    """Wrapper leggero di inferenza sul modulo PyTorch `ActionMaskingPPOTorchRLModule` di RLlib.

    Consente l'esecuzione della policy sia nel simulatore sia nel servizio gRPC
    dello Zone Controller in `serverledge-infrascaler` senza avviare un cluster Ray.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        config: PPOConfig,
        *,
        module: RLModule | None = None,
        seed: int | None = None,
    ) -> None:
        self._config = config
        super().__init__(
            obs_dim,
            action_dim,
            module_class=ActionMaskingPPOTorchRLModule,
            model_config=DefaultModelConfig(
                fcnet_hiddens=list(config.hidden_sizes),
                fcnet_activation='relu',
                vf_share_layers=False,
            ),
            checkpoint_path=config.checkpoint_path,
            module=module,
            seed=seed,
        )

    ### Action selection ###

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        *,
        rng: np.random.Generator,
        deterministic: bool | None = None,
    ) -> int:
        """Seleziona un'azione ammissibile tramite forward_inference del modulo RLlib."""
        batch, mask_arr = self._prepare_inference_batch(obs, action_mask)

        # Estrae i logit dal modulo PyTorch senza tracciare i gradienti.
        with torch.no_grad():
            outs = self._module.forward_inference(batch)
            logits = outs[Columns.ACTION_DIST_INPUTS][0].detach().cpu().numpy()

        # Applica il mascheramento lato NumPy e sceglie argmax (deterministico) o softmax (stocastico).
        use_det = self._config.deterministic if deterministic is None else deterministic
        masked_logits = np.where(mask_arr, logits, -np.inf)
        if use_det:
            return int(np.argmax(masked_logits))

        shifted = np.where(mask_arr, masked_logits - np.max(masked_logits), -np.inf)
        probs = np.where(mask_arr, np.exp(shifted), 0.0)
        probs = probs / np.sum(probs)
        return int(rng.choice(self._action_dim, p=probs))
