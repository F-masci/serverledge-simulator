"""Modulo PyTorch Ray RLlib per Double DQN con action masking (New API Stack)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from gymnasium import spaces
from ray.rllib.algorithms.dqn.default_dqn_rl_module import QF_PREDS
from ray.rllib.algorithms.dqn.torch.default_dqn_torch_rl_module import DefaultDQNTorchRLModule
from ray.rllib.core.columns import Columns
from ray.rllib.utils.annotations import override
from ray.rllib.utils.torch_utils import FLOAT_MIN


class ActionMaskingDQNTorchRLModule(DefaultDQNTorchRLModule):
    """
    Modulo PyTorch RLlib per Double/Dueling DQN con action masking su spazio osservazione Dict.

    Si aspetta osservazioni con chiavi:
      - 'observations': Box(shape=(obs_dim,), dtype=float32)
      - 'action_mask': Box(0.0, 1.0, shape=(action_dim,), dtype=float32)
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
                'ActionMaskingDQNTorchRLModule richiede uno spazio osservazione gymnasium.spaces.Dict'
            )
        if 'observations' not in observation_space.spaces or 'action_mask' not in observation_space.spaces:
            raise ValueError("Lo spazio osservazione deve contenere le chiavi 'observations' e 'action_mask'")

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

    @override(DefaultDQNTorchRLModule)
    def setup(self) -> None:
        super().setup()
        self.observation_space = self._full_observation_space

    @staticmethod
    def _split_batch(batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, Any]]:
        obs = batch[Columns.OBS]
        if not isinstance(obs, Mapping) or 'observations' not in obs or 'action_mask' not in obs:
            raise ValueError("Il batch deve contenere obs['observations'] e obs['action_mask']")
        action_mask = obs['action_mask']
        inner_batch = {**batch, Columns.OBS: obs['observations']}
        return action_mask, inner_batch

    @override(DefaultDQNTorchRLModule)
    def _qf_forward_helper(self, batch: dict[str, Any], encoder: Any, head: Any) -> dict[str, Any]:
        action_mask, inner = self._split_batch(batch)
        outs = super()._qf_forward_helper(inner, encoder, head)
        q_vals = outs[QF_PREDS]
        mask = action_mask.to(device=q_vals.device) > 0.5
        outs[QF_PREDS] = torch.where(mask, q_vals, torch.full_like(q_vals, FLOAT_MIN))
        return outs

    @override(DefaultDQNTorchRLModule)
    def _forward_exploration(self, batch: dict[str, Any], t: int) -> dict[str, Any]:
        """Epsilon-greedy mascherato: campiona azioni casuali esclusivamente tra quelle ammissibili."""
        qf_outs = self.compute_q_values(batch)
        q_vals = qf_outs[QF_PREDS]
        exploit_actions = torch.argmax(q_vals, dim=-1)

        self.epsilon_schedule.update(t)
        epsilon = self.epsilon_schedule.get_current_value()

        action_mask = batch[Columns.OBS]['action_mask'].to(device=q_vals.device)
        valid_probs = (action_mask > 0.5).float()
        # Fallback di sicurezza nel caso estremo di maschera nulla (non dovrebbe mai accadere: HOLD è sempre valido).
        row_sums = valid_probs.sum(dim=-1, keepdim=True)
        valid_probs = torch.where(row_sums > 0.0, valid_probs, torch.ones_like(valid_probs))
        random_actions = torch.multinomial(valid_probs, num_samples=1).squeeze(dim=-1)

        bsz = q_vals.shape[0]
        actions = torch.where(
            torch.rand((bsz,), device=q_vals.device) < epsilon,
            random_actions,
            exploit_actions,
        )
        output: dict[str, Any] = {Columns.ACTIONS: actions}
        if Columns.STATE_OUT in qf_outs:
            output[Columns.STATE_OUT] = qf_outs[Columns.STATE_OUT]
        return output
