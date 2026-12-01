"""Evaluation framework for ADG.

Per spec §12: Metrics, E2E evaluation, experiment runner, statistics.
"""

from adg.evaluation.metrics import (
    compute_asking_metrics,
    compute_three_way_metrics,
    normalize_answer,
    score_answer,
)
from adg.evaluation.simple_eval import SimpleEvalResult, compute_gold_action, simple_evaluate

__all__ = [
    "SimpleEvalResult",
    "compute_asking_metrics",
    "compute_gold_action",
    "compute_three_way_metrics",
    "normalize_answer",
    "score_answer",
    "simple_evaluate",
]
