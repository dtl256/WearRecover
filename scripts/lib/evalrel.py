"""Evaluation helpers for the reliability criterion versus wear-time inclusion rules."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .conformal import (best_rule, cqr_apply, cqr_fit, isotonic_fit, reliability, risk_bound, rule_table,
                        select_threshold)
from .predictor import H_GRID, QN

OUT = {"steps": ("s", "true_steps"), "cadence": ("c", "true_cadence")}


def complete_week(df):
    """Weeks with every minute observed: their weekly value is known, so nothing is imputed."""
    return df.frac_missing.values <= 0 if "frac_missing" in df else np.zeros(len(df), bool)


def pin_complete(Q, df, outcome):
    """Collapse the predictive distribution of complete weeks onto the observed value."""
    cw = complete_week(df)
    if cw.any():
        Q = Q.copy()
        Q[cw] = floor(df, outcome)[cw, None]
    return Q


def quantiles(df, model, outcome):
    k = OUT[outcome][0]
    return pin_complete(df[[f"{model}_{k}_{q}" for q in QN]].values, df, outcome)


def floor(df, outcome):
    return df[f"E0_{OUT[outcome][0]}"].values


def threshold_rules(df, outcome, family="all"):
    """Candidate wear-time rules.
    valid-day family: >= d days with >= h observed minutes, mean over those days (conventional);
    imputation family: same-time-of-day imputation with a threshold on total wear time, or on
    >= d days with >= h minutes, plus the UK Biobank rule and 'any data'."""
    k = OUT[outcome][0]
    wear = df[[f"wear_day{d}" for d in range(1, 8)]].values
    tot = wear.sum(1)
    e2 = df[f"E2_{k}"].values
    rules = {}
    if family in ("all", "valid"):
        for h in H_GRID:
            nv = (wear >= h).sum(1)
            est = df[f"VDh{h}_{k}"].values
            for d in range(1, 8):
                rules[f"{h}min_x{d}d"] = (nv >= d, est)
    if family in ("all", "imputed"):
        for h in range(4320, 10081, 120):
            rules[f"imputed_total{h // 60}h"] = (tot >= h, e2)
        for h in H_GRID:
            nv = (wear >= h).sum(1)
            for d in range(1, 8):
                rules[f"imputed_{h}min_x{d}d"] = (nv >= d, e2)
        rules["UKB+E2"] = (df.ukb_pass.values.astype(bool), e2)
        rules["any+E2"] = (tot > 0, e2)
    return rules


def named_rules(rules):
    return {"R1 (10 h x 4 d)": rules["600min_x4d"], "R2 (UK Biobank, imputed)": rules["UKB+E2"],
            "R3 (22.8 h x 3 d)": rules["1368min_x3d"]}


def cal_folds(groups, seed, frac_fit=0.5):
    """Split calibration participants (not weeks) into a fitting half and a threshold-testing half.
    The split depends only on the participant identifiers and the seed, so every model and rule shares it."""
    ug = np.unique(groups)
    perm = np.random.default_rng(seed + 991).permutation(len(ug))
    fit_ids = ug[perm[: int(round(frac_fit * len(ug)))]]
    return np.isin(groups, fit_ids)


def calibrate(cal, model, outcome, delta, alpha, w, seed, conf=0.95, min_part=50):
    """CQR and the isotonic map on the fitting half; fixed-sequence threshold test on the testing half.
    tau is on the reliability-score scale; the isotonic map converts scores to calibrated probabilities."""
    y = cal[OUT[outcome][1]].values
    fit = cal_folds(cal.row.values, seed)
    Q = quantiles(cal, model, outcome)
    fl = floor(cal, outcome)
    adj = cqr_fit(Q[fit], y[fit], w[fit])
    Qc = pin_complete(cqr_apply(Q, adj, fl), cal, outcome)
    score, med = reliability(Qc, delta)
    exceed = np.abs(med - y) > delta
    iso = isotonic_fit(score[fit], ~exceed[fit], w[fit])
    tst = ~fit
    # candidate thresholds come from the fitting half only (200 quantiles of its scores), so the testing half
    # is used for nothing but the fixed-sequence test
    grid = np.unique(np.quantile(score[fit], np.linspace(1.0, 0.0, 201)))[::-1]
    tau, path = select_threshold(score[tst], exceed[tst], w[tst], cal.row.values[tst], alpha,
                                 conf=conf, min_part=min_part, grid=grid)
    return {"adj": adj, "iso": iso, "tau": tau, "path": path,
            "n_fit": int(len(np.unique(cal.row.values[fit]))), "n_test": int(len(np.unique(cal.row.values[tst])))}


def apply(test, model, outcome, delta, calib):
    Q = quantiles(test, model, outcome)
    Qc = pin_complete(cqr_apply(Q, calib["adj"], floor(test, outcome)), test, outcome)
    score, med = reliability(Qc, delta)
    sel = score >= calib["tau"] if calib["tau"] is not None else np.zeros(len(score), bool)
    return Qc, med, score, sel


def rule_candidates(cal, outcome, delta, alpha, w, seed, estimates=None, conf=0.95, min_part=50):
    """Evaluate every wear-time rule once, on the threshold-testing half of the calibration participants
    (the same participants and error bound used for the reliability criterion).
    estimates: optional dict label -> estimate array replacing each rule's own estimator (same-predictor analysis).
    Returns the table and the best rule overall, per family, and per replacement estimator."""
    y = cal[OUT[outcome][1]].values
    tst = ~cal_folds(cal.row.values, seed)
    sub = cal[tst].reset_index(drop=True)
    rules = threshold_rules(sub, outcome)
    rows = rule_table(rules, y[tst], delta, w[tst], sub.row.values, conf, min_part)
    for r in rows:
        r["estimator"] = "own"
    best = {"all": best_rule(rows, alpha),
            "valid": best_rule(rows, alpha, threshold_rules(sub, outcome, "valid").keys()),
            "imputed": best_rule(rows, alpha, threshold_rules(sub, outcome, "imputed").keys())}
    for lab, est in (estimates or {}).items():
        swapped = {n: (ret, est[tst]) for n, (ret, _) in rules.items()}
        rr = rule_table(swapped, y[tst], delta, w[tst], sub.row.values, conf, min_part)
        for r in rr:
            r["estimator"] = lab
        rows += rr
        best[lab] = best_rule(rr, alpha)
    return pd.DataFrame(rows), best


def summarise(sel, est, y, delta, w, groups, rng=None, B=None):
    exc = np.abs(est - y) > delta
    exc = np.where(np.isnan(est), True, exc)
    e, lo, hi, npart = risk_bound(exc, sel, w, groups, 0.95, two_sided=True)
    return {"retention": float(np.average(sel, weights=w)), "exceed": e, "exceed_lo": lo,
            "exceed_hi": hi, "n_selected": int(sel.sum()), "n_participants_selected": npart}


def paired_retention_diff(sel_a, sel_b, w, groups, rng, B=2000):
    ug, inv = np.unique(groups, return_inverse=True)
    a = np.bincount(inv, weights=w * sel_a, minlength=len(ug))
    b = np.bincount(inv, weights=w * sel_b, minlength=len(ug))
    n = np.bincount(inv, weights=w, minlength=len(ug))
    est = (a.sum() - b.sum()) / n.sum()
    idx = rng.integers(0, len(ug), (B, len(ug)))
    d = (a[idx].sum(1) - b[idx].sum(1)) / n[idx].sum(1)
    return float(est), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def risk_coverage(score, est, y, delta, w, n_pts=101):
    """Exceedance among the top-ranked fraction c of weeks, for c on a grid; and its area (AURC)."""
    exc = (np.abs(est - y) > delta) | np.isnan(est)
    o = np.argsort(-score, kind="stable")
    cw = np.cumsum(w[o])
    ce = np.cumsum((w * exc)[o])
    cov = cw / cw[-1]
    grid = np.linspace(0.05, 1, n_pts)
    idx = np.minimum(np.searchsorted(cov, grid), len(cov) - 1)
    risk = ce[idx] / cw[idx]
    return pd.DataFrame({"coverage": grid, "risk": risk}), float(np.trapz(risk, grid) / (grid[-1] - grid[0]))


def crps_from_quantiles(Q, y):
    from .conformal import QS
    e = y[:, None] - Q
    return (2 * np.maximum(QS * e, (QS - 1) * e)).mean(1)
