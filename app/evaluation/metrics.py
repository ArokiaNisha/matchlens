"""Pure ranking metrics and bootstrap confidence intervals."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence


def precision_at_k(ranked: Sequence, labels: dict, k: int, min_label: int = 2) -> float:
    """Share of the top k that are relevant. Unlabeled items count as irrelevant (conservative)."""
    return sum(1 for j in ranked[:k] if labels.get(j, 0) >= min_label) / k


def recall_at_k(ranked: Sequence, labels: dict, k: int, min_label: int = 2) -> float | None:
    """Pooled recall: relevant items in the top k over relevant items in the labeled pool."""
    relevant = {j for j, lab in labels.items() if lab >= min_label}
    if not relevant:
        return None
    return len(relevant & set(ranked[:k])) / len(relevant)


def ndcg_at_k(ranked: Sequence, labels: dict, k: int) -> float | None:
    gains = [labels.get(j, 0) for j in ranked[:k]]
    dcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(labels.values(), reverse=True)[:k]
    idcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else None


def unlabeled_at_k(ranked: Sequence, labels: dict, k: int) -> int:
    return sum(1 for j in ranked[:k] if j not in labels)


def bootstrap_ci(values: Sequence[float], seed: int = 13, n_boot: int = 1000, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean over personas (the unit of sampling)."""
    vals = list(values)
    if len(vals) < 2:
        v = vals[0] if vals else 0.0
        return v, v
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(vals, k=len(vals))) / len(vals) for _ in range(n_boot))
    return means[int(alpha / 2 * n_boot)], means[int((1 - alpha / 2) * n_boot) - 1]


def paired_bootstrap_diff(a: dict[str, float], b: dict[str, float], seed: int = 13) -> dict:
    """Mean of (b - a) over shared personas, with a bootstrap CI. Positive favours b."""
    keys = sorted(set(a) & set(b))
    diffs = [b[k] - a[k] for k in keys]
    if not diffs:
        return {"n": 0, "mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    lo, hi = bootstrap_ci(diffs, seed)
    return {"n": len(diffs), "mean_diff": sum(diffs) / len(diffs), "ci_low": lo, "ci_high": hi}


def cohens_kappa(a: Sequence[int], b: Sequence[int]) -> float | None:
    """Agreement between two labelers on categorical labels."""
    n = len(a)
    if n == 0 or n != len(b):
        return None
    cats = sorted(set(a) | set(b))
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((sum(1 for x in a if x == c) / n) * (sum(1 for y in b if y == c) / n) for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
