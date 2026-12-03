"""Configurazione della directory locale dei log Ray RLlib sotto `.ray/` nel progetto."""

import os
from pathlib import Path

DEFAULT_RAY_LOG_DIR: Path = Path(__file__).resolve().parent.parent / '.ray' / 'results'


def configure_ray_log_dir(results_dir: str | Path | None = None) -> Path:
    """Indirizza la directory dei risultati locali di Ray/Tune sotto `.ray/results/` invece di `~/ray_results`."""
    base_dir = Path(results_dir).resolve() if results_dir is not None else DEFAULT_RAY_LOG_DIR
    base_dir.mkdir(parents=True, exist_ok=True)

    target = str(base_dir)
    os.environ.setdefault('RAY_AIR_LOCAL_CACHE_DIR', target)
    os.environ.setdefault('TUNE_RESULT_DIR', target)

    # Aggiorna il path predefinito di Trainable se Ray Tune è già stato importato.
    try:
        from ray.tune.trainable import trainable as ray_trainable

        ray_trainable.DEFAULT_STORAGE_PATH = target
    except Exception:
        pass

    return base_dir
