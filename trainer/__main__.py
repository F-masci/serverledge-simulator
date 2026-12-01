"""Punto di ingresso CLI per l'addestramento dello scaler PPO con Ray RLlib."""

import argparse
import os
from pathlib import Path

from .ddqn import train_rllib_ddqn
from .ppo import train_rllib_ppo
from .report_html import render_training_html_report


def _resolve_cli_path(path: Path) -> Path:
    """Risolve il percorso canonico e verifica che resti nella directory di lavoro corrente."""
    resolved = os.path.realpath(path)
    base_dir = os.path.realpath(os.getcwd())
    if resolved != base_dir and not resolved.startswith(base_dir + os.sep):
        raise ValueError(f'Percorso fuori dalla directory consentita: {path}')
    return Path(resolved)


def _detect_default_gpus() -> float:
    """Rileva automaticamente la presenza di una GPU CUDA disponibile per PyTorch."""
    try:
        import torch
        return 1.0 if torch.cuda.is_available() else 0.0
    except Exception:
        return 0.0


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Addestra lo scaler regionale PPO tramite Gymnasium e Ray RLlib',
    )
    parser.add_argument('scenario', type=Path, help='File di scenario YAML, TOML o JSON')
    parser.add_argument('--algo', choices=('ppo', 'ddqn'), default='ppo', help='Algoritmo RL da addestrare (default: ppo)')
    parser.add_argument('--region', type=str, default=None, help='Regione target (default: primary_region)')
    parser.add_argument('--iterations', type=int, default=10, help='Numero di iterazioni RLlib (default: 10)')
    parser.add_argument('--max-steps', type=int, default=50, help='Passi Delta massimi per episodio (default: 50)')
    parser.add_argument('--max-arrivals', type=int, default=None, help='Limite arrivi esterni per episodio')
    parser.add_argument('--max-time', type=float, default=None, help='Orizzonte temporale episodio in secondi')
    parser.add_argument('--workers', type=int, default=4, help='Numero di EnvRunner paralleli Ray (default: 4)')
    parser.add_argument('--gpus', type=float, default=None, help='GPU per learner (default: rilevamento automatico CUDA)')
    parser.add_argument('--randomize-workload', action='store_true', help='Abilita domain randomization su tempi e ampiezze dei picchi in training')
    parser.add_argument('--checkpoint', type=Path, default=None, help='Directory in cui salvare il checkpoint RLlib')
    parser.add_argument('--html', type=Path, default=None, help='Percorso del report HTML di addestramento (default: <checkpoint>/training_report.html)')
    parser.add_argument('--seed', type=int, default=None, help='Seed opzionale (default: seed dello scenario)')
    args = parser.parse_args()

    gpus = _detect_default_gpus() if args.gpus is None else args.gpus
    print(
        f"Avvio training {args.algo.upper()}: workers={args.workers}, gpus={gpus}, "
        f"randomize_workload={args.randomize_workload}"
    )

    scenario_path = _resolve_cli_path(args.scenario)
    checkpoint_dir = _resolve_cli_path(args.checkpoint) if args.checkpoint is not None else None
    html_path = (
        _resolve_cli_path(args.html)
        if args.html is not None
        else (checkpoint_dir / 'training_report.html' if checkpoint_dir is not None else None)
    )

    train_fn = train_rllib_ddqn if args.algo == 'ddqn' else train_rllib_ppo
    result = train_fn(
        scenario_path,
        num_iterations=args.iterations,
        region=args.region,
        max_arrivals=args.max_arrivals,
        max_time_s=args.max_time,
        max_steps=args.max_steps,
        num_env_runners=args.workers,
        num_gpus_per_learner=gpus,
        checkpoint_dir=checkpoint_dir,
        randomize_workload=args.randomize_workload,
        seed=args.seed,
    )
    for row in result['history']:
        print(
            f"Iter {row['training_iteration']:>3} | "
            f"return_mean={row['episode_return_mean']} | "
            f"len_mean={row['episode_len_mean']} | "
            f"steps={row['num_env_steps_sampled_lifetime']}"
        )

    base_dir = Path(os.path.realpath(os.getcwd()))
    try:
        rel_scenario = scenario_path.relative_to(base_dir)
    except ValueError:
        rel_scenario = scenario_path
    ckpt_arg = result['checkpoint_path'] or (str(checkpoint_dir) if checkpoint_dir is not None else 'checkpoints/ppo_training')
    try:
        rel_ckpt = Path(ckpt_arg).relative_to(base_dir)
    except ValueError:
        rel_ckpt = Path(ckpt_arg)
    arrivals_hint = args.max_arrivals if args.max_arrivals is not None else 2000
    compare_cmd = (
        f"./examples/comparison/compare.sh run --scenario {rel_scenario} "
        f"--scaler-checkpoint {rel_ckpt} --arrivals {arrivals_hint} --no-build --down"
    )

    if result['checkpoint_path'] is not None:
        best_iter = result.get('best_iteration')
        best_ret = result.get('best_return_mean')
        if best_iter is not None and best_ret is not None:
            print(
                f"Best checkpoint salvato (iter {best_iter}, return_mean={best_ret:.2f}) in: "
                f"{result['checkpoint_path']}"
            )
        else:
            print(f"Checkpoint salvato in: {result['checkpoint_path']}")

    if html_path is not None:
        html_content = render_training_html_report(
            scenario_path=scenario_path,
            checkpoint_path=result['checkpoint_path'],
            region=args.region,
            iterations=args.iterations,
            workers=args.workers,
            gpus=gpus,
            max_steps=args.max_steps,
            max_arrivals=args.max_arrivals,
            duration_s=float(result.get('duration_s', 0.0)),
            history=result['history'],
            compare_command=compare_cmd,
        )
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(html_content, encoding='utf-8')
        print(f"Report HTML salvato in: {html_path}")

    print("\nPer confrontare il nuovo agente RL con Serverledge reale:")
    print(f"  {compare_cmd}")


if __name__ == '__main__':
    main()
