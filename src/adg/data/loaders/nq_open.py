"""NQ-open dataset loader.

Per spec §9.1: Load NQ-open from Hugging Face Hub.
TODO(verify): Dataset ID, fields, license before real implementation.
"""

from collections.abc import Iterator
from pathlib import Path

from adg.core.errors import DataError
from adg.core.logging import get_logger
from adg.data.schema import Example, GoldInterpretation

log = get_logger(__name__)


class NQOpenLoader:
    """Loader for NQ-open dataset.

    Per spec §9.1: Open-domain QA from Natural Questions.
    Source: Hugging Face Hub (TODO(verify): exact dataset_id)
    """

    def __init__(self, dataset_id: str = "google-research-datasets/nq_open"):
        """Initialize NQ-open loader.

        Args:
            dataset_id: Hugging Face dataset ID
        """
        self.dataset_id = dataset_id
        self._current_split = "validation"

        log.info("nq_open_loader_init", dataset_id=dataset_id)

    def load(
        self,
        split: str = "validation",
        cache_dir: Path | None = None,
    ) -> Iterator[Example]:
        """Load NQ-open examples.

        Args:
            split: Dataset split (train/validation/test)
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

        log.info("nq_open_load_start", split=split)
        self._current_split = split

        try:
            dataset = load_dataset(
                self.dataset_id,
                split=split,
                cache_dir=str(cache_dir) if cache_dir else None,
            )
        except Exception as e:
            raise DataError(f"Failed to load {self.dataset_id}: {e}") from e

        for idx, raw_example in enumerate(dataset):
            try:
                example = self._map_to_common_schema(raw_example, idx)
                yield example
            except Exception as e:
                log.warning("nq_open_example_skip", idx=idx, error=str(e))
                continue

        log.info("nq_open_load_complete", split=split, count=len(dataset))

    def verify_schema(self) -> dict[str, str]:
        """Verify NQ-open schema.

        Returns:
            Metadata dict with dataset_id, fields, license

        Raises:
            DataError: If verification fails
        """
        # TODO(verify): Load dataset and check fields:
        # Expected fields: question, answer (list[str])
        # Record findings in docs/VERIFIED_FACTS.md
        return {
            "dataset_id": self.dataset_id,
            "status": "unverified",
            "expected_fields": "question, answer",
            "license": "TODO(verify)",
        }

    def _map_to_common_schema(self, raw_example: dict, example_idx: int) -> Example:
        """Map raw NQ-open example to common schema.

        Per spec §9.2: NQ-open → is_ambiguous=False, one interpretation.

        Args:
            raw_example: Raw example from HF datasets
            example_idx: Index for generating example_id

        Returns:
            Example in common schema
        """
        # Normalize split name: validation -> dev, train -> train
        split_normalized = "dev" if self._current_split == "validation" else self._current_split
        example_id = f"nq_open:{split_normalized}:{example_idx}"

        # NQ-open has single answer (not ambiguous)
        answers = raw_example.get("answer", [])

        interp = GoldInterpretation(
            interp_id=f"{example_id}::i0",
            disambiguated_question=raw_example["question"],
            answers=answers,
        )

        return Example(
            example_id=example_id,
            dataset="nq_open",
            split=split_normalized,
            original_id=str(example_idx),
            question=raw_example["question"],
            is_ambiguous=False,
            interpretations=[interp],
            gold_answers=answers,
        )


__all__ = ["NQOpenLoader"]
