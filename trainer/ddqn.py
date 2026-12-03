"""Configurazione e addestramento Double DQN tramite Ray RLlib sull'ambiente Gymnasium."""

import logging
import time
import warnings
from pathlib import Path
from typing import Any

import ray
from ray.rllib.algorithms.dqn import DQNConfig as RLlibDQNConfig
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from simulator.io.scenario import Scenario
from scaler.rllib import ActionMaskingDQNTorchRLModule

from ._ray_logging import make_ray_logger_creator
from .env import ServerledgeScalingEnv


def build_rllib_ddqn_config(
    scenario: Scenario | str | Path,
    *,
    num_iterations: int | None = None,
    region: str | None = None,
    max_arrivals: int | None = None,
    max_time_s: float | None = None,
    max_steps: int | None = 50,
    num_env_runners: int = 0,
    num_gpus_per_learner: float = 0.0,
    randomize_workload: bool = False,
    seed: int | None = None,
) -> RLlibDQNConfig:
    """Costruisce una `ray.rllib.algorithms.dqn.DQNConfig` (Double + Dueling DQN) pronta per lo scenario."""
    loaded = scenario if isinstance(scenario, Scenario) else Scenario.load(Path(scenario))
    target_region = region or loaded.primary_region
    region_cfg = loaded.regions[target_region]
    scaler_cfg = region_cfg.scaler if region_cfg.scaler is not None else loaded.scaler
    ddqn_cfg = scaler_cfg.ddqn

    scenario_ref: Scenario | str = (
        scenario if isinstance(scenario, Scenario) else str(Path(scenario).resolve())
    )
    env_config: dict[str, Any] = {
        'scenario': scenario_ref,
        'region': target_region,
        'max_arrivals': max_arrivals,
        'max_time_s': max_time_s,
        'max_steps': max_steps,
        'randomize_workload': randomize_workload,
        'seed': seed if seed is not None else loaded.seed,
    }

    steps_per_iter = max(ddqn_cfg.batch_size * 4, 512)
    if num_iterations is not None and num_iterations > 1:
        total_steps = max(1, num_iterations * steps_per_iter)
        lr_schedule: float | list[list[float | int]] = [
            [0, float(ddqn_cfg.learning_rate)],
            [total_steps, float(ddqn_cfg.learning_rate) * 0.1],
        ]
        eps_schedule: list[list[float | int]] = [
            [0, float(ddqn_cfg.epsilon_start)],
            [int(total_steps * 0.7), float(ddqn_cfg.epsilon_end)],
        ]
    else:
        lr_schedule = float(ddqn_cfg.learning_rate)
        eps_schedule = [
            [0, float(ddqn_cfg.epsilon_start)],
            [1000, float(ddqn_cfg.epsilon_end)],
        ]

    return (
        RLlibDQNConfig()
        .api_stack(
            enable_rl_module_and_learner=True,
            enable_env_runner_and_connector_v2=True,
        )
        .environment(ServerledgeScalingEnv, env_config=env_config)
        .framework('torch')
        .rl_module(
            rl_module_spec=RLModuleSpec(
                module_class=ActionMaskingDQNTorchRLModule,
                model_config=DefaultModelConfig(
                    fcnet_hiddens=list(ddqn_cfg.hidden_sizes),
                    fcnet_activation='relu',
                ),
            ),
        )
        .env_runners(num_env_runners=num_env_runners)
        .learners(num_learners=0, num_gpus_per_learner=num_gpus_per_learner)
        .training(
            double_q=True,
            dueling=ddqn_cfg.dueling,
            num_atoms=1,
            lr=lr_schedule,
            gamma=ddqn_cfg.gamma,
            train_batch_size_per_learner=ddqn_cfg.batch_size,
            num_steps_sampled_before_learning_starts=ddqn_cfg.num_steps_sampled_before_learning_starts,
            target_network_update_freq=ddqn_cfg.target_network_update_freq,
            epsilon=eps_schedule,
            replay_buffer_config={
                'type': 'PrioritizedEpisodeReplayBuffer',
                'capacity': ddqn_cfg.buffer_size,
                'alpha': 0.6,
                'beta': 0.4,
            },
        )
        .reporting(min_sample_timesteps_per_iteration=steps_per_iter)
        .debugging(seed=seed if seed is not None else loaded.seed)
    )


def train_rllib_ddqn(
    scenario: Scenario | str | Path,
    *,
    num_iterations: int = 10,
    region: str | None = None,
    max_arrivals: int | None = None,
    max_time_s: float | None = None,
    max_steps: int | None = 50,
    num_env_runners: int = 0,
    num_gpus_per_learner: float = 0.0,
    checkpoint_dir: str | Path | None = None,
    randomize_workload: bool = False,
    seed: int | None = None,
) -> dict[str, Any]:
    """Addestra l'autoscaler Double DQN tramite Ray RLlib salvando il best checkpoint."""
    if not ray.is_initialized():
        ray.init(
            ignore_reinit_error=True,
            include_dashboard=False,
            logging_level=logging.ERROR,
            log_to_driver=False,
        )
    logging.getLogger('ray.rllib').setLevel(logging.ERROR)

    started_at = time.perf_counter()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='.*new API stack.*')
        config = build_rllib_ddqn_config(
            scenario,
            num_iterations=num_iterations,
            region=region,
            max_arrivals=max_arrivals,
            max_time_s=max_time_s,
            max_steps=max_steps,
            num_env_runners=num_env_runners,
            num_gpus_per_learner=num_gpus_per_learner,
            randomize_workload=randomize_workload,
            seed=seed,
        )
        algo = config.build_algo(logger_creator=make_ray_logger_creator('DDQN'))

    history: list[dict[str, Any]] = []
    saved_path: str | None = None
    best_return_mean: float | None = None
    best_iteration: int | None = None
    resolved_ckpt = str(Path(checkpoint_dir).resolve()) if checkpoint_dir is not None else None
    try:
        for _ in range(num_iterations):
            result = algo.train()
            env_runners = result.get('env_runners', {})
            iteration = result.get('training_iteration')
            return_mean = env_runners.get('episode_return_mean')
            history.append({
                'training_iteration': iteration,
                'episode_return_mean': return_mean,
                'episode_return_min': env_runners.get('episode_return_min'),
                'episode_return_max': env_runners.get('episode_return_max'),
                'episode_len_mean': env_runners.get('episode_len_mean'),
                'num_env_steps_sampled_lifetime': result.get('num_env_steps_sampled_lifetime'),
            })
            if return_mean is not None and (best_return_mean is None or float(return_mean) > best_return_mean):
                best_return_mean = float(return_mean)
                best_iteration = iteration
                if resolved_ckpt is not None:
                    saved = algo.save_to_path(resolved_ckpt)
                    saved_path = str(saved)
        module = algo.get_module()
        if resolved_ckpt is not None and saved_path is None:
            saved = algo.save_to_path(resolved_ckpt)
            saved_path = str(saved)
    finally:
        algo.stop()

    return {
        'history': history,
        'module': module,
        'checkpoint_path': saved_path,
        'best_iteration': best_iteration,
        'best_return_mean': best_return_mean,
        'duration_s': time.perf_counter() - started_at,
    }
