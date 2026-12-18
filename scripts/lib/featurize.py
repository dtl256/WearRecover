"""Shared inputs for the learned estimators: 15-min patch tensors, week-level summaries and covariates.
Only the observed minutes (x * m) enter; the complete week is never seen at prediction time."""
from __future__ import annotations

import numpy as np

from .data import peak30
from .estimators import (e0_observed_sum, e1_rate_scaled, impute_eb, impute_time_of_day, observed,
                         valid_day_mean)
from .runest import curves_for
from .wearfeat import PERIODS

T, BIN, NB = 1440, 15, 96
SCALAR_NAMES = ["e0", "e1", "e2", "e4", "vd600", "cad_e0", "cad_e2", "cad_vd600", "frac_missing",
                "days_ge10h", "days_ge1368", "zero_days", "age", "female", "bmi"] + \
               [f"cover_{k}" for k in PERIODS] + [f"obs_{k}" for k in PERIODS]


def featurize(x, m, cov, strata, curves, k_eb):
    """Return patches (B,7,96,5) float32, scalars (B,S) float32, and floors (B,2): E0 steps, E0 cadence.
    cov: array (B,3) with age, female, BMI (NaN allowed)."""
    o = observed(x, m)
    pc = curves_for(strata, curves)
    x2 = impute_time_of_day(x, m, pc, "mean")
    x4 = impute_eb(x, m, pc, k_eb)
    B = len(x)
    ob = o.reshape(B, 7, NB, BIN)
    mb = m.reshape(B, 7, NB, BIN)
    patches = np.stack([np.log1p(ob.sum(3)), mb.mean(3), np.log1p(ob.max(3)),
                        np.log1p(x2.reshape(B, 7, NB, BIN).sum(3)),
                        np.log1p(pc.reshape(B, 1, NB, BIN).sum(3).repeat(7, 1))], -1).astype(np.float32)
    e0 = e0_observed_sum(x, m)
    e2 = x2.sum((1, 2)) / 7
    e1 = np.nan_to_num(e1_rate_scaled(x, m), nan=e2)
    vd, _ = valid_day_mean(x, m, 600)
    vd = np.nan_to_num(vd, nan=e2)
    per_day = m.sum(2)
    valid = per_day >= 600
    top = np.partition(o, -30, axis=2)[:, :, -30:].mean(2)
    cad_e0 = peak30(o)
    cad_vd = np.where(valid.sum(1) > 0, (top * valid).sum(1) / np.maximum(valid.sum(1), 1), cad_e0)
    cov = np.asarray(cov, float)
    sc = [e0, e1, e2, x4.sum((1, 2)) / 7, vd]
    sc = [s / 10000.0 for s in sc] + [cad_e0 / 100, peak30(x2) / 100, cad_vd / 100, 1 - m.mean((1, 2)),
                                      valid.sum(1) / 7, (per_day >= 1368).sum(1) / 7, (per_day == 0).sum(1) / 7,
                                      cov[:, 0] / 80, cov[:, 1], np.nan_to_num(cov[:, 2], nan=29.0) / 30]
    sc += [m[:, :, a:b].mean((1, 2)) for a, b in PERIODS.values()]
    sc += [np.log1p(o[:, :, a:b].sum((1, 2)) / 7) / 10 for a, b in PERIODS.values()]
    scalars = np.column_stack(sc).astype(np.float32)
    floors = np.column_stack([e0, cad_e0]).astype(np.float32)
    return patches, scalars, floors
