"""AmbigQA dataset loader.

Per spec §9.1: Load AmbigQA from Hugging Face Hub.
TODO(verify): Dataset ID, fields, license before real implementation.
"""

from collections.abc import Iterator
from pathlib import Path

from adg.core.errors import DataError
from adg.core.logging import get_logger
from adg.data.schema import Example, GoldInterpretation

log = get_logger(__name__)


class AmbigQALoader:
    """Loader for AmbigQA dataset.

    Per spec §9.1: Ambiguous open-domain questions with disambiguated QA pairs.
    Source: Hugging Face Hub (TODO(verify): exact dataset_id)
    """

    def __init__(self, dataset_id: str = "sewon/ambig_qa", config: str = "full"):
        """Initialize AmbigQA loader.

        Args:
            dataset_id: Hugging Face dataset ID
            config: Dataset config (light/full) - full includes all annotations
        """
        self.dataset_id = dataset_id
        self.config = config
        self._current_split = "validation"

        log.info("ambigqa_loader_init", dataset_id=dataset_id, config=config)

    def load(
        self,
        split: str = "validation",
        cache_dir: Path | None = None,
    ) -> Iterator[Example]:
        """Load AmbigQA examples.

        Args:
            split: Dataset split (train/validation)
            cache_dir: Cache directory for HF datasets

        Yields:
            Example objects in common schema

        Raises:
            DataError: If loading fails
        """
        try:
            from datasets import load_dataset
        except ImportError as e:
            raise DataError("datasets library not installed. Run: pip install datasets") from e

        log.info("ambigqa_load_start", split=split)
        self._current_split = split

        try:
            dataset = load_dataset(
                self.dataset_id,
                self.config,
                split=split,
                cache_dir=str(cache_dir) if cache_dir else None,
            )
        except Exception as e:
            raise DataError(f"Failed to load {self.dataset_id}: {e}") from e

        for idx, raw_example in enumerate(dataset):
            try:
                example = self._map_to_common_schema(raw_example)
                yield example
            except Exception as e:
                log.warning("ambigqa_example_skip", idx=idx, error=str(e))
                continue

        log.info("ambigqa_load_complete", split=split, count=len(dataset))

    def verify_schema(self) -> dict[str, str]:
        """Verify AmbigQA schema.

        Returns:
            Metadata dict with dataset_id, fields, license

        Raises:
            DataError: If verification fails
        """
        # TODO(verify): Load dataset and check fields:
        # Expected fields: id, question, annotations (with type, answer, qaPairs)
        # Record findings in docs/VERIFIED_FACTS.md
        return {
            "dataset_id": self.dataset_id,
            "config": self.config,
            "status": "unverified",
            "expected_fields": "id, question, annotations",
            "license": "TODO(verify)",
        }

    def _map_to_common_schema(self, raw_example: dict) -> Example:
        """Map raw AmbigQA example to common schema.

        Per spec §9.2:
        - multipleQAs → is_ambiguous=True, each qaPair becomes GoldInterpretation
        - singleAnswer → is_ambiguous=False, one interpretation

        Args:
            raw_example: Raw example from HF datasets

        Returns:
            Example in common schema
        """
        # Normalize split name: validation -> dev, train -> train
        split_normalized = "dev" if self._current_split == "validation" else self._current_split
        example_id = f"ambigqa:{split_normalized}:{raw_example['id']}"

        # Annotations in HF datasets format: dict of lists
        # {'type': [...], 'answer': [...], 'qaPairs': [...]}
        annotations = raw_example.get("annotations", {})
        ann_types = annotations.get("type", [])

        # Check if ANY annotation is multipleQAs (not just the first one)
        is_ambiguous = "multipleQAs" in ann_types

        interpretations: list[GoldInterpretation] = []
        gold_answers: list[str] = []

        if is_ambiguous:
            # Find the multipleQAs annotation index and use its qaPairs
            multi_idx = ann_types.index("multipleQAs")
            qa_pairs_list = annotations.get("qaPairs", [])
            qa_pair_dict = qa_pairs_list[multi_idx] if multi_idx < len(qa_pairs_list) else {}

            # qaPairs[i] = {'question': [q1, q2, ...], 'answer': [[a1], [a2], ...]}
            questions = qa_pair_dict.get("question", [])
            answers_list = qa_pair_dict.get("answer", [])

            for i, disambig_q in enumerate(questions):
                answers = answers_list[i] if i < len(answers_list) else []
                interp = GoldInterpretation(
                    interp_id=f"{example_id}::i{i}",
                    disambiguated_question=disambig_q,
                    answers=answers,
                )
                interpretations.append(interp)
                gold_answers.extend(answers)
        else:
            # Single answer - use first annotation's answer
            answer_lists = annotations.get("answer", [[]])
            answer_list = answer_lists[0] if answer_lists else []
            interp = GoldInterpretation(
                interp_id=f"{example_id}::i0",
                disambiguated_question=raw_example["question"],
                answers=answer_list,
            )
            interpretations.append(interp)
            gold_answers = answer_list

        return Example(
            example_id=example_id,
            dataset="ambigqa",
            split=split_normalized,
            original_id=raw_example["id"],
            question=raw_example["question"],
            is_ambiguous=is_ambiguous,
            interpretations=interpretations,
            gold_answers=gold_answers,
            source_metadata={"raw_annotations": annotations},
        )


__all__ = ["AmbigQALoader"]
