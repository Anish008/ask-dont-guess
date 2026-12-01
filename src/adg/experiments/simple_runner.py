"""Simple experiment runner for Option 2.5.

Runs methods on examples sequentially, computes metrics, outputs results.
"""

from pathlib import Path
from typing import Any

from pydantic import BaseModel

from adg.core.logging import get_logger
from adg.core.types import Query
from adg.data.schema import Example
from adg.evaluation.simple_eval import simple_evaluate
from adg.methods.base import Method, MethodOutput

log = get_logger(__name__)


class RunConfig(BaseModel):
    """Experiment run configuration.

    Args:
        run_name: Name for this run
        output_dir: Directory to save results
        n_examples: Number of examples per dataset (None = all)
        seed: Random seed
    """

    run_name: str
    output_dir: Path
    n_examples: int | None = 50
    seed: int = 42


class MethodResult(BaseModel):
    """Results for one method.

    Args:
        method_name: Method name
        n_examples: Number of examples evaluated
        n_ambiguous: Number of ambiguous examples
        n_clear: Number of clear examples
        three_way_accuracy: 3-way accuracy
        ask_precision: ASK precision
        ask_recall: ASK recall
        ask_f1: ASK F1
        answer_em: Answer exact match
        answer_f1: Answer token F1
        n_answered: Number of ANSWER decisions
        n_asked: Number of ASK decisions
        n_abstained: Number of ABSTAIN decisions
        avg_time_per_example: Average time per example (seconds)
    """

    method_name: str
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
    avg_time_per_example: float


class ExperimentResults(BaseModel):
    """Results for full experiment.

    Args:
        run_name: Run name
        methods: Results per method
        config: Run configuration
    """

    run_name: str
    methods: list[MethodResult]
    config: dict[str, Any]


def run_method_on_examples(
    method: Method,
    examples: list[Example],
    show_progress: bool = True,
) -> tuple[list[MethodOutput], float]:
    """Run a method on a list of examples.

    Args:
        method: Method to run
        examples: Examples to evaluate
        show_progress: Whether to show progress

    Returns:
        Tuple of (outputs, avg_time_per_example)
    """
    import time

    outputs = []
    total_time = 0.0

    for i, ex in enumerate(examples, 1):
        if show_progress and i % 10 == 0:
            log.info("progress", method=method.name, done=i, total=len(examples))

        query = Query(query_id=ex.example_id, text=ex.question)

        start = time.time()
        output = method.decide(query)
        elapsed = time.time() - start

        outputs.append(output)
        total_time += elapsed

    avg_time = total_time / len(examples) if examples else 0.0

    return outputs, avg_time


def run_experiment(
    methods: list[Method],
    examples: list[Example],
    config: RunConfig,
) -> ExperimentResults:
    """Run experiment: evaluate all methods on all examples.

    Args:
        methods: List of methods to evaluate
        examples: List of examples to test on
        config: Run configuration

    Returns:
        Experiment results
    """
    log.info(
        "experiment_start",
        run_name=config.run_name,
        n_methods=len(methods),
        n_examples=len(examples),
    )

    results = []

    for method in methods:
        log.info("method_start", method=method.name, n_examples=len(examples))

        # Run method on all examples
        outputs, avg_time = run_method_on_examples(method, examples)

        # Compute metrics
        eval_result = simple_evaluate(examples, outputs)

        # Store results
        method_result = MethodResult(
            method_name=method.name,
            n_examples=eval_result.n_examples,
            n_ambiguous=eval_result.n_ambiguous,
            n_clear=eval_result.n_clear,
            three_way_accuracy=eval_result.three_way_accuracy,
            ask_precision=eval_result.ask_precision,
            ask_recall=eval_result.ask_recall,
            ask_f1=eval_result.ask_f1,
            answer_em=eval_result.answer_em,
            answer_f1=eval_result.answer_f1,
            n_answered=eval_result.n_answered,
            n_asked=eval_result.n_asked,
            n_abstained=eval_result.n_abstained,
            avg_time_per_example=avg_time,
        )

        results.append(method_result)

        log.info(
            "method_complete",
            method=method.name,
            accuracy=method_result.three_way_accuracy,
            ask_f1=method_result.ask_f1,
        )

    log.info("experiment_complete", run_name=config.run_name)

    return ExperimentResults(
        run_name=config.run_name,
        methods=results,
        config=config.model_dump(),
    )


def save_results(results: ExperimentResults, output_dir: Path) -> None:
    """Save experiment results to files.

    Args:
        results: Experiment results
        output_dir: Output directory
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save JSON
    json_path = output_dir / f"{results.run_name}_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        f.write(results.model_dump_json(indent=2))

    log.info("results_saved_json", path=json_path)

    # Save CSV
    csv_path = output_dir / f"{results.run_name}_results.csv"
    with csv_path.open("w", encoding="utf-8") as f:
        # Header
        f.write(
            "method,n_examples,3way_acc,ask_p,ask_r,ask_f1,ans_em,ans_f1,"
            "n_answer,n_ask,n_abstain,time_per_ex\n"
        )

        # Rows
        for m in results.methods:
            f.write(
                f"{m.method_name},{m.n_examples},{m.three_way_accuracy:.3f},"
                f"{m.ask_precision:.3f},{m.ask_recall:.3f},{m.ask_f1:.3f},"
                f"{m.answer_em:.3f},{m.answer_f1:.3f},"
                f"{m.n_answered},{m.n_asked},{m.n_abstained},"
                f"{m.avg_time_per_example:.1f}\n"
            )

    log.info("results_saved_csv", path=csv_path)

    # Save markdown table
    md_path = output_dir / f"{results.run_name}_results.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write(f"# Results: {results.run_name}\n\n")

        f.write(
            "| Method | 3-way Acc | ASK F1 | Answer EM | Answer F1 | ANSWER | ASK | ABSTAIN |\n"
        )
        f.write(
            "|--------|-----------|--------|-----------|-----------|--------|-----|----------|\n"
        )

        for m in results.methods:
            f.write(
                f"| {m.method_name} | {m.three_way_accuracy:.3f} | "
                f"{m.ask_f1:.3f} | {m.answer_em:.3f} | {m.answer_f1:.3f} | "
                f"{m.n_answered} | {m.n_asked} | {m.n_abstained} |\n"
            )

        f.write(f"\n**Examples:** {results.methods[0].n_examples} ")
        f.write(
            f"({results.methods[0].n_ambiguous} ambiguous, {results.methods[0].n_clear} clear)\n"
        )

    log.info("results_saved_md", path=md_path)


__all__ = [
    "ExperimentResults",
    "MethodResult",
    "RunConfig",
    "run_experiment",
    "run_method_on_examples",
    "save_results",
]
