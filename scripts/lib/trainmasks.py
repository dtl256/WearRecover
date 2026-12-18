"""Mixture of missingness structures used to train the learned estimators (new draw every epoch)."""
from __future__ import annotations

import numpy as np

from .masks import make_masks

MIX = {"M5": 0.45, "M1": 0.05, "M2": 0.15, "M3": 0.1, "M4": 0.1, "M6": 0.05, "M7": 0.1}


def sample_training_masks(rng, x, strata, donor_masks, donor_strata):
    n = len(x)
    kinds = rng.choice(list(MIX), size=n, p=np.array(list(MIX.values())))
    out = np.ones((n, 7, 1440), bool)
    for k in MIX:
        idx = np.flatnonzero(kinds == k)
        if len(idx) == 0:
            continue
        if k == "M5":
            out[idx] = make_masks(rng, "M5", n=len(idx), donor_masks=donor_masks, donor_strata=donor_strata,
                                  target_strata=strata[idx])
        elif k == "M7":
            out[idx] = make_masks(rng, "M7", n=len(idx))
        else:
            for j in idx:  # per-sample missing fraction
                f = float(rng.uniform(0.02, 0.6))
                out[j] = make_masks(rng, k, x=x[j:j + 1], n=1, f=f)[0]
    return out


def permute_days(rng, x):
    """Day-order augmentation: the weekly mean is invariant to the order of days."""
    perm = np.argsort(rng.random((len(x), 7)), axis=1)
    return np.take_along_axis(x, perm[:, :, None], axis=1)
