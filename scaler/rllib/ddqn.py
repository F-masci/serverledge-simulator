"""Modulo PyTorch e wrapper di inferenza Ray RLlib per Double DQN con action masking."""

from typing import Any

import numpy as np
import torch
from ray.rllib.algorithms.dqn.default_dqn_rl_module import QF_PREDS
from ray.rllib.algorithms.dqn.torch.default_dqn_torch_rl_module import DefaultDQNTorchRLModule
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from ray.rllib.core.rl_module.rl_module import RLModule
from ray.rllib.utils.annotations import override

from ..config import DDQNConfig
from ._masking import _ActionMaskingRLModuleMixin
from ._policy import _RLlibInferencePolicy


#################################
### DQN action-masking module ###
#################################

class ActionMaskingDQNTorchRLModule(_ActionMaskingRLModuleMixin, DefaultDQNTorchRLModule):
    """Modulo PyTorch RLlib per Double/Dueling DQN con action masking su spazio osservazione Dict."""

    ### Forward passes ###

    @override(DefaultDQNTorchRLModule)
    def _qf_forward_helper(self, batch: dict[str, Any], encoder: Any, head: Any) -> dict[str, Any]:
        """Calcola i Q-value mascherando con `FLOAT_MIN` le azioni vietate (sia online sia target)."""
        action_mask, inner = self._split_batch(batch)
        outs = super()._qf_forward_helper(inner, encoder, head)

        # Impedisce a argmax e al bootstrap Double DQN di selezionare azioni non ammissibili.
        outs[QF_PREDS] = self._mask_tensor(outs[QF_PREDS], action_mask)
        return outs

    @override(DefaultDQNTorchRLModule)
    def _forward_exploration(self, batch: dict[str, Any], t: int) -> dict[str, Any]:
        """Epsilon-greedy mascherato: campiona azioni casuali esclusivamente tra quelle ammissibili."""
        # Calcola l'azione greedy sui Q-value già mascherati da _qf_forward_helper.
        qf_outs = self.compute_q_values(batch)
        q_vals = qf_outs[QF_PREDS]
        exploit_actions = torch.argmax(q_vals, dim=-1)

        # Aggiorna il decadimento di epsilon al passo corrente t.
        self.epsilon_schedule.update(t)
        epsilon = self.epsilon_schedule.get_current_value()

        # Campiona un'azione casuale uniforme solo tra le azioni valide nella maschera.
        action_mask = batch[Columns.OBS]['action_mask'].to(device=q_vals.device)
        random_actions = self._sample_valid_random_actions(action_mask)

        # Sceglie tra esplorazione casuale valida e azione greedy in base a epsilon.
        explore = torch.rand((q_vals.shape[0],), device=q_vals.device) < epsilon
        output: dict[str, Any] = {Columns.ACTIONS: torch.where(explore, random_actions, exploit_actions)}
        if Columns.STATE_OUT in qf_outs:
            output[Columns.STATE_OUT] = qf_outs[Columns.STATE_OUT]
        return output

    ### Helpers ###

    @staticmethod
    def _sample_valid_random_actions(action_mask: torch.Tensor) -> torch.Tensor:
        """Campiona uniformemente un'azione ammissibile per ciascun elemento del batch."""
        valid_probs = (action_mask > 0.5).float()
        # Fallback di sicurezza nel caso estremo di maschera nulla (HOLD dovrebbe essere sempre valido).
        row_sums = valid_probs.sum(dim=-1, keepdim=True)
        valid_probs = torch.where(row_sums > 0.0, valid_probs, torch.ones_like(valid_probs))
        return torch.multinomial(valid_probs, num_samples=1).squeeze(dim=-1)


#########################
### RLlib DDQN policy ###
#########################

class RLlibDDQNPolicy(_RLlibInferencePolicy):
    """Wrapper leggero di inferenza sul modulo PyTorch `ActionMaskingDQNTorchRLModule`."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        config: DDQNConfig,
        *,
        module: RLModule | None = None,
        seed: int | None = None,
    ) -> None:
        self._config = config
        super().__init__(
            obs_dim,
            action_dim,
            module_class=ActionMaskingDQNTorchRLModule,
            model_config=DefaultModelConfig(
                fcnet_hiddens=list(config.hidden_sizes),
                fcnet_activation='relu',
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
        """Seleziona un'azione ammissibile tramite forward_inference del modulo Double DQN."""
        batch, mask_arr = self._prepare_inference_batch(obs, action_mask)

        # Estrae l'azione greedy direttamente dai Q-value mascherati del modulo PyTorch.
        with torch.no_grad():
            outs = self._module.forward_inference(batch)
            action = int(outs[Columns.ACTIONS][0].detach().cpu().item())

        # Fallback difensivo: se l'azione scelta non fosse valida, ripiega sulla prima azione ammissibile.
        if not mask_arr[action]:
            valid_indices = np.flatnonzero(mask_arr)
            return int(valid_indices[0])
        return action
