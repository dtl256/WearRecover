"""Shared helpers: population minute curves, and running all model-free estimators on masked weeks."""
from __future__ import annotations

import numpy as np

from .data import peak30
from .estimators import (e0_observed_sum, e1_rate_scaled, hot_deck, impute_eb, impute_time_of_day,
                         observed, valid_day_mean)

STRATA = ["20-39_0", "20-39_1", "40-59_0", "40-59_1", "60+_0", "60+_1"]


def stratum_labels(df):
    return (df.age_group.astype(str) + "_" + df.female.astype(int).astype(str)).values


def population_curves(x_ref, strata_ref):
    """Mean minute-of-day step curve per age-sex stratum, from complete reference weeks."""
    curves = {}
    for s in STRATA:
        sel = strata_ref == s
        curves[s] = x_ref[sel].mean((0, 1)) if sel.any() else x_ref.mean((0, 1))
    return curves


def curves_for(strata, curves):
    return np.stack([curves[s] for s in strata]).astype(np.float32)


def run_model_free(x, m, strata, curves, k_eb, rng=None, donor_days=None, donor_strata=None,
                   batch=512, with_hotdeck=False):
    """Return dict estimator -> (steps, cadence) arrays for a batch of masked weeks."""
    out = {k: ([], []) for k in ["E0", "E1", "VD600", "VD1368", "E2", "E3", "E4"] + (["E5"] if with_hotdeck else [])}
    for a in range(0, len(x), batch):
        xb, mb, sb = x[a:a + batch], m[a:a + batch], strata[a:a + batch]
        pc = curves_for(sb, curves)
        o = observed(xb, mb)
        out["E0"][0].append(e0_observed_sum(xb, mb)); out["E0"][1].append(peak30(o))
        out["E1"][0].append(e1_rate_scaled(xb, mb)); out["E1"][1].append(peak30(o))
        for h in (600, 1368):
            e, nv = valid_day_mean(xb, mb, h)
            valid = (mb.sum(2) >= h)
            top = np.partition(o, -30, axis=2)[:, :, -30:].mean(2)
            cad = np.where(nv > 0, (top * valid).sum(1) / np.maximum(nv, 1), np.nan)
            out[f"VD{h}"][0].append(e); out[f"VD{h}"][1].append(cad)
        for name, xc in [("E2", impute_time_of_day(xb, mb, pc, "mean")),
                         ("E3", impute_time_of_day(xb, mb, pc, "median")),
                         ("E4", impute_eb(xb, mb, pc, k_eb))]:
            out[name][0].append(xc.sum((1, 2)) / xc.shape[1]); out[name][1].append(peak30(xc))
        if with_hotdeck:
            s, c = hot_deck(xb, mb, donor_days, donor_strata, sb, rng, n_draws=5)
            out["E5"][0].append(s.mean(1)); out["E5"][1].append(c.mean(1))
    return {k: (np.concatenate(v[0]), np.concatenate(v[1])) for k, v in out.items()}
