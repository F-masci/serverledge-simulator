"""Configurazione della directory locale dei log Ray RLlib sotto `.ray/` nel progetto."""

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
import tempfile
from typing import Any

from ray.tune.logger import Logger, UnifiedLogger

DEFAULT_RAY_LOG_DIR: Path = Path(__file__).resolve().parent.parent / '.ray' / 'results'


def make_ray_logger_creator(
    prefix: str,
    results_dir: str | Path | None = None,
) -> Callable[[dict[str, Any]], Logger]:
    """Restituisce un `logger_creator` RLlib che salva i log sotto `.ray/results/` invece di `~/ray_results`."""
    base_dir = Path(results_dir).resolve() if results_dir is not None else DEFAULT_RAY_LOG_DIR

    def _logger_creator(config: dict[str, Any]) -> Logger:
        base_dir.mkdir(parents=True, exist_ok=True)
        timestr = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        logdir = tempfile.mkdtemp(prefix=f'{prefix}_{timestr}_', dir=str(base_dir))
        return UnifiedLogger(config, logdir, loggers=None)

    return _logger_creator
