"""Dataset loaders for evaluation."""

import random

from adg.data.loaders.ambigqa import AmbigQALoader
from adg.data.loaders.base import DatasetLoader
from adg.data.loaders.nq_open import NQOpenLoader
from adg.data.schema import Example


def load_ambigqa(
    split: str = "validation", n_samples: int | None = None, seed: int = 42
) -> list[Example]:
    """Load AmbigQA examples.

    Args:
        split: Dataset split (train/validation)
        n_samples: If set, randomly sample N examples
        seed: Random seed for sampling

    Returns:
        List of Example objects
    """
    loader = AmbigQALoader()
    examples = list(loader.load(split=split))

    if n_samples and n_samples < len(examples):
        rng = random.Random(seed)
        examples = rng.sample(examples, n_samples)

    return examples


def load_nq_open(
    split: str = "validation", n_samples: int | None = None, seed: int = 42
) -> list[Example]:
    """Load NQ-open examples.

    Args:
        split: Dataset split (train/validation)
        n_samples: If set, randomly sample N examples
        seed: Random seed for sampling

    Returns:
        List of Example objects
    """
    loader = NQOpenLoader()
    examples = list(loader.load(split=split))

    if n_samples and n_samples < len(examples):
        rng = random.Random(seed)
        examples = rng.sample(examples, n_samples)

    return examples


def load_mixed_sample(n_per_dataset: int = 50, seed: int = 42) -> dict[str, list[Example]]:
    """Load a mixed sample from datasets.

    Args:
        n_per_dataset: Number of examples to sample per dataset
        seed: Random seed

    Returns:
        Dict mapping dataset name to list of examples
    """
    return {
        "ambigqa": load_ambigqa(split="validation", n_samples=n_per_dataset, seed=seed),
        "nq_open": load_nq_open(split="validation", n_samples=n_per_dataset, seed=seed),
    }


__all__ = [
    "AmbigQALoader",
    "DatasetLoader",
    "NQOpenLoader",
    "load_ambigqa",
    "load_mixed_sample",
    "load_nq_open",
]
