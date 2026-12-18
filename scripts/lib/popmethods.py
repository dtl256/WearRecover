"""Seven ways to turn incomplete device weeks into national estimates (P1-P7), each returning design-based
estimates for the national mean and the age-standardised income gap.

P1 strict rule (>=1,368 min on >=3 days), valid-day mean
P2 lenient rule (>=600 min on >=4 days), valid-day mean
P3 as P2, inverse probability of inclusion weights
P4 UK Biobank rule (>=72 h, every hour covered), same-time-of-day imputation
P5 everyone with data, nearest-neighbour hot-deck multiple imputation
P6 everyone with data, multiple imputation from the calibrated WearRecover predictive distribution
P7 reliability >= tau, WearRecover estimate, inverse probability of being reliable
P6g, P7g as P6 and P7 with the gradient-boosted quantiles in place of WearRecover (same calibration and MI)
P6a as P6 with an additional inverse-probability weight for having a device record among examined adults

Complete weeks (every minute observed) enter every approach with their observed value; nothing is imputed.
When the complete-week values of the people analysed are known (semi-synthetic experiment), every single-value
approach is also evaluated with those true values on the same people and weights ("<method>|true"): its
difference from the truth is the selection (composition) bias, and the remainder is the prediction bias.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .conformal import QS
from .survey import Design, rubin

IPW_COVS = ["age_group", "female", "race", "pir_group", "education", "bmi_group", "health"]
METHODS = ["P1", "P2", "P3", "P4", "P5", "P6", "P7"]


def sample_quantiles(Q, u):
    """Inverse-CDF draws from the piecewise-linear predictive distribution (same tails as conformal.cdf)."""
    lo_w = np.maximum(Q[:, 1] - Q[:, 0], 1e-6) * (QS[0] / (QS[1] - QS[0]))
    hi_w = np.maximum(Q[:, 6] - Q[:, 5], 1e-6) * ((1 - QS[6]) / (QS[6] - QS[5]))
    xs = np.column_stack([Q[:, 0] - lo_w, Q, Q[:, 6] + hi_w])
    ps = np.concatenate([[0.0], QS, [1.0]])
    k = np.clip(np.searchsorted(ps, u, side="right") - 1, 0, len(ps) - 2)
    r = np.arange(len(Q))[:, None] if u.ndim == 2 else np.arange(len(Q))
    if u.ndim == 2:
        x0, x1 = xs[r, k], xs[r, k + 1]
    else:
        x0, x1 = xs[r, k], xs[r, k + 1]
    t = (u - ps[k]) / (ps[k + 1] - ps[k])
    return x0 + t * (x1 - x0)


def ipw(df, included):
    X = pd.get_dummies(df[IPW_COVS].astype(str), drop_first=True).astype(float).values
    lr = LogisticRegression(max_iter=3000, C=1.0).fit(X, included)
    pr = np.clip(lr.predict_proba(X)[:, 1], 0.02, 1)
    return 1.0 / pr


def _estimands(des, y, df, domain=None, extra_w=None, gaps=("income",)):
    out = {}
    e, i = des.mean(y, domain, extra_w)
    out["mean"] = (e, des.var(i))
    for g in gaps:
        col, hi, lo = {"income": ("pir_group", ">=3.5", "<=1.3"), "education": ("education", "College+", "<HS"),
                       "race": ("race", "NH White", "NH Black")}[g]
        e, i = des.gap(y, df[col].values, hi, lo, df.age_group.values, domain, extra_w)
        out[f"gap_{g}"] = (e, des.var(i))
    return out


def mi_draws(Qc, floor_, complete, rng, n_mi):
    """Draws from the calibrated predictive distribution, never below the observed floor; complete weeks fixed."""
    u = rng.random((len(Qc), n_mi))
    d = np.maximum(sample_quantiles(Qc, u), floor_[:, None])
    return np.where(complete[:, None], floor_[:, None], d)


def estimate_all(df, pred, Qc, score, tau, hd_draws, des: Design, rng, n_mi=20, gaps=("income",),
                 gbm=None, truth=None, avail_w=None):
    """df: participants (aligned with pred). gbm: optional (Qc, score - tau) for the gradient-boosted quantiles.
    truth: optional complete-week values. avail_w: optional device-availability weights.
    Returns long frame: method, estimand, est, se, lo, hi, n_used."""
    wear = pred[[f"wear_day{d}" for d in range(1, 8)]].values
    complete = pred.frac_missing.values <= 0
    e0 = pred.E0_s.values
    res = []

    def single(method, y, dom, extra_w=None):
        if truth is not None:
            _single(f"{method}|true", truth, dom, extra_w)
        _single(method, y, dom, extra_w)

    def _single(method, y, dom, extra_w=None):
        for k, (e, v) in _estimands(des, y, df, dom, extra_w, gaps).items():
            se = np.sqrt(v)
            from scipy import stats
            tq = stats.t.ppf(0.975, des.df)
            res.append({"method": method, "estimand": k, "est": e, "se": se, "lo": e - tq * se, "hi": e + tq * se,
                        "n_used": int(dom.sum())})

    def multiple(method, draws, dom, extra_w=None):
        per = {}
        for j in range(draws.shape[1]):
            for k, (e, v) in _estimands(des, draws[:, j], df, dom, extra_w, gaps).items():
                per.setdefault(k, ([], []))
                per[k][0].append(e); per[k][1].append(v)
        for k, (es, vs) in per.items():
            q, se, lo, hi = rubin(es, vs, des.df)
            res.append({"method": method, "estimand": k, "est": q, "se": se, "lo": lo, "hi": hi, "n_used": int(dom.sum())})

    r3 = (wear >= 1368).sum(1) >= 3
    r1 = (wear >= 600).sum(1) >= 4
    anyd = wear.sum(1) > 0
    single("P1", pred.VDh1368_s.values, r3)
    single("P2", pred.VDh600_s.values, r1)
    single("P3", pred.VDh600_s.values, r1, ipw(df, r1))
    single("P4", pred.E2_s.values, pred.ukb_pass.values.astype(bool))
    hd_draws = np.where(complete[:, None], e0[:, None], hd_draws)
    multiple("P5", np.where(anyd[:, None], hd_draws, np.nan), anyd)
    draws = mi_draws(Qc, e0, complete, rng, n_mi)
    multiple("P6", np.where(anyd[:, None], draws, np.nan), anyd)
    if avail_w is not None:
        multiple("P6a", np.where(anyd[:, None], draws, np.nan), anyd, avail_w)
    rel = (score >= tau) & anyd
    single("P7", np.where(complete, e0, Qc[:, 3]), rel, ipw(df, rel))
    if gbm is not None:
        Qg, sg = gbm
        multiple("P6g", np.where(anyd[:, None], mi_draws(Qg, e0, complete, rng, n_mi), np.nan), anyd)
        relg = (sg >= 0) & anyd
        single("P7g", np.where(complete, e0, Qg[:, 3]), relg, ipw(df, relg))
    return pd.DataFrame(res)
