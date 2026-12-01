"""Dataset pipeline for ADG evaluation.

Loaders for AmbigQA, CLAMBER, NQ-open with common schema.
"""

from adg.data.loaders import load_ambigqa, load_mixed_sample, load_nq_open
from adg.data.schema import Example, GoldInterpretation

__all__ = [
    "Example",
    "GoldInterpretation",
    "load_ambigqa",
    "load_mixed_sample",
    "load_nq_open",
]
