from __future__ import annotations

import random
from collections.abc import Sequence


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of a - b and its 95% interval, resampling items (same items in both, same order).

    It covers which questions were sampled, not run-to-run variance: use several seeds for that.
    """
    if len(a) != len(b) or not a:
        raise ValueError("paired_bootstrap needs two non-empty sequences of equal length")
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_boot))
    return sum(diffs) / n, means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]
