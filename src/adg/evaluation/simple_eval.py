"""Simple evaluation for Option 2.5: basic metrics without full infrastructure.

Computes 3-way accuracy and E2E accuracy on a list of examples.
"""

from typing import Literal

from pydantic import BaseModel

from adg.data.schema import Example
from adg.evaluation.metrics import (
    compute_asking_metrics,
    compute_three_way_metrics,
    score_answer,
)
from adg.methods.base import MethodOutput


class SimpleEvalResult(BaseModel):
    """Simple evaluation result.

    Args:
        n_examples: Number of examples evaluated
        n_ambiguous: Number of ambiguous examples
        n_clear: Number of clear examples
        three_way_accuracy: Overall 3-way accuracy
        ask_precision: ASK precision on ambiguous questions
        ask_recall: ASK recall on ambiguous questions
        ask_f1: ASK F1 score
        answer_em: Exact match on ANSWER decisions
        answer_f1: Token F1 on ANSWER decisions
        n_answered: Number of ANSWER decisions
        n_asked: Number of ASK decisions
        n_abstained: Number of ABSTAIN decisions
    """

    n_examples: int
    n_ambiguous: int
    n_clear: int
    three_way_accuracy: float
    ask_precision: float
    ask_recall: float
    ask_f1: float
    answer_em: float
    answer_f1: float
    n_answered: int
    n_asked: int
    n_abstained: int


def compute_gold_action(example: Example) -> Literal["ANSWER", "ASK", "ABSTAIN"]:
    """Compute gold action for an example.

    Simple rule:
    - ASK if ambiguous (multiple interpretations)
    - ANSWER if clear (single interpretation)
    - ABSTAIN if no interpretations (shouldn't happen in practice)

    Args:
        example: Example to compute gold action for

    Returns:
        Gold action
    """
    if not example.interpretations:
        return "ABSTAIN"

    if example.is_ambiguous:
        return "ASK"

    return "ANSWER"


def simple_evaluate(
    examples: list[Example],
    outputs: list[MethodOutput],
) -> SimpleEvalResult:
    """Simple evaluation: compute basic metrics.

    Args:
        examples: List of examples
        outputs: List of method outputs (same order as examples)

    Returns:
        Simple evaluation result
    """
    if len(examples) != len(outputs):
        msg = f"Length mismatch: {len(examples)} examples, {len(outputs)} outputs"
        raise ValueError(msg)

    # Compute gold actions
    gold_actions = [compute_gold_action(ex) for ex in examples]
    gold_is_ambiguous = [ex.is_ambiguous for ex in examples]

    # Extract predicted actions
    predicted_actions = [out.action for out in outputs]

    # Count by action
    n_answered = sum(1 for a in predicted_actions if a == "ANSWER")
    n_asked = sum(1 for a in predicted_actions if a == "ASK")
    n_abstained = sum(1 for a in predicted_actions if a == "ABSTAIN")

    # 3-way metrics
    three_way = compute_three_way_metrics(
        predicted_actions=predicted_actions,
        gold_actions=gold_actions,
        gold_is_ambiguous=gold_is_ambiguous,
    )

    # Asking metrics
    asking = compute_asking_metrics(
        predicted_actions=predicted_actions,
        gold_is_ambiguous=gold_is_ambiguous,
    )

    # Answer correctness (only on ANSWER decisions)
    answer_indices = [i for i, a in enumerate(predicted_actions) if a == "ANSWER"]

    if answer_indices:
        em_scores = []
        f1_scores = []

        for i in answer_indices:
            pred_answer = outputs[i].message
            # For clear questions, use first interpretation's answers
            # For ambiguous, we'd need intended interpretation (skip for now)
            gold_answers = examples[i].gold_answers

            em, f1 = score_answer(pred_answer, gold_answers)
            em_scores.append(em)
            f1_scores.append(f1)

        answer_em = sum(em_scores) / len(em_scores)
        answer_f1 = sum(f1_scores) / len(f1_scores)
    else:
        answer_em = 0.0
        answer_f1 = 0.0

    return SimpleEvalResult(
        n_examples=len(examples),
        n_ambiguous=sum(gold_is_ambiguous),
        n_clear=len(gold_is_ambiguous) - sum(gold_is_ambiguous),
        three_way_accuracy=three_way.accuracy,
        ask_precision=asking.precision,
        ask_recall=asking.recall,
        ask_f1=asking.f1,
        answer_em=answer_em,
        answer_f1=answer_f1,
        n_answered=n_answered,
        n_asked=n_asked,
        n_abstained=n_abstained,
    )


__all__ = [
    "SimpleEvalResult",
    "compute_gold_action",
    "simple_evaluate",
]
