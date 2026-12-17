"""E12 lockbox (plan.md): 20% of learners drawn once with seed 20272 and set aside before any E12 model is fitted.
Development learners = the other 80%. Deterministic from the learner list and the seed; no learner list is written."""
import numpy as np

LOCK_SEED, LOCK_SHARE = 20272, 0.2


def lockbox_mask(d):
    """Boolean array over rows of d: True for rows of lockbox learners."""
    L = np.sort(d.learner_id.unique())
    rng = np.random.default_rng(LOCK_SEED)
    lock = set(rng.choice(L, int(round(LOCK_SHARE * len(L))), replace=False))
    return d.learner_id.isin(lock).values
