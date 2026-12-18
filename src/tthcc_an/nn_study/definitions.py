from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from tthcc_an.nn_study.config import NnTruthCategory


@lru_cache(maxsize=256)
def _compiled_mask(expression: str):
    return compile(expression.lstrip(" \t"), "<NN study mask>", "eval")


def evaluate_mask(expression: str, columns: dict[str, np.ndarray], size: int) -> np.ndarray:
    if not expression.strip():
        return np.ones(size, dtype=bool)
    namespace: dict[str, Any] = dict(columns)
    namespace["np"] = np
    try:
        value = eval(_compiled_mask(expression), {"__builtins__": {}}, namespace)
    except NameError as exc:
        raise KeyError(f"Unknown branch in configured expression '{expression}': {exc}") from exc
    mask = np.asarray(value, dtype=bool)
    if mask.ndim == 0:
        mask = np.full(size, bool(mask), dtype=bool)
    if mask.shape != (size,):
        raise ValueError(
            f"Expression '{expression}' returned shape {mask.shape}; expected ({size},)."
        )
    return mask


def assign_truth_categories(
    categories: list[NnTruthCategory],
    columns: dict[str, np.ndarray],
    size: int,
) -> np.ndarray:
    truth_index = np.full(size, -1, dtype=np.int16)
    assignment_count = np.zeros(size, dtype=np.int8)
    for index, category in enumerate(categories):
        mask = evaluate_mask(category.expression, columns, size)
        truth_index[mask] = index
        assignment_count += mask.astype(np.int8)
    overlap = assignment_count > 1
    if np.any(overlap):
        raise ValueError(
            f"Truth-category definitions overlap for {int(np.sum(overlap))} selected events."
        )
    return truth_index


def classify_truth_categories(
    categories: list[NnTruthCategory],
    columns: dict[str, np.ndarray],
    size: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Classify with first-match precedence while retaining coverage diagnostics."""
    truth_index = np.full(size, -1, dtype=np.int16)
    assignment_count = np.zeros(size, dtype=np.int16)
    masks: dict[str, np.ndarray] = {}
    for index, category in enumerate(categories):
        mask = evaluate_mask(category.expression, columns, size)
        masks[category.name] = mask
        truth_index[mask & (truth_index < 0)] = index
        assignment_count += mask.astype(np.int16)
    return truth_index, assignment_count, masks
