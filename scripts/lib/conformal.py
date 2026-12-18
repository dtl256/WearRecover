"""Calibration of predictive quantiles and the reliability criterion.

1. Weighted conformalised quantile regression (CQR) widens each symmetric quantile pair so that its
   coverage holds on the calibration participants, weighted towards the full device population.
2. The reliability score R(delta) = F(m + delta) - F(m - delta) is the predicted probability that the
   point estimate m (the calibrated median) lies within delta of the complete-week value.
3. CQR and an isotonic map from score to probability are fitted on one half of the calibration participants,
   which also supplies the candidate thresholds (200 quantiles of its scores); the other half is used only to
   test those thresholds from the strictest downwards (fixed-sequence testing). A threshold is accepted while the upper 95% confidence
   bound of the error rate among selected weeks is <= alpha.
4. Error-rate bounds are Korn-Graubard intervals: Clopper-Pearson limits with an effective sample size derived
   from the participant-clustered (linearised) variance. With no observed errors the effective sample size is the
   number of selected participants, so zero observed errors never give a zero bound.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.isotonic import IsotonicRegression

QS = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
PAIRS = [(0, 6), (1, 5), (2, 4)]


def wquantile(v, w, q):
    o = np.argsort(v)
    v, w = v[o], w[o]
    c = np.cumsum(w) / w.sum()
    return v[min(np.searchsorted(c, q), len(v) - 1)]


def cqr_fit(Q, y, w):
    """Return additive widening for each pair (lo, hi) from calibration quantiles Q (n,7)."""
    adj = {}
    n = len(y)
    for lo, hi in PAIRS:
        level = QS[hi] - QS[lo]
        E = np.maximum(Q[:, lo] - y, y - Q[:, hi])
        adj[(lo, hi)] = wquantile(E, w, min(1.0, level * (1 + 1 / n)))
    return adj


def cqr_apply(Q, adj, floor):
    Q = Q.copy()
    for (lo, hi), c in adj.items():
        Q[:, lo] -= c
        Q[:, hi] += c
    Q = np.maximum.accumulate(Q, axis=1)  # keep quantiles monotone
    return np.maximum(Q, floor[:, None])


def cdf(Q, v):
    """Piecewise-linear predictive CDF through (Q_k, QS_k) with linear tails to 0 and 1."""
    n = len(Q)
    out = np.empty(n)
    for i in range(n):
        q = Q[i]
        lo_w = max(q[1] - q[0], 1e-6) * (QS[0] / (QS[1] - QS[0]))
        hi_w = max(q[6] - q[5], 1e-6) * ((1 - QS[6]) / (QS[6] - QS[5]))
        xs = np.concatenate([[q[0] - lo_w], q, [q[6] + hi_w]])
        ps = np.concatenate([[0.0], QS, [1.0]])
        xs = np.maximum.accumulate(xs + np.arange(len(xs)) * 1e-9)
        out[i] = np.interp(v[i], xs, ps)
    return out


def reliability(Q, delta):
    m = Q[:, 3]
    return cdf(Q, m + delta) - cdf(Q, m - delta), m


def isotonic_fit(score, ok, w):
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip", increasing=True)
    iso.fit(score, ok.astype(float), sample_weight=w)
    return iso




def risk_bound(exceed, sel, w, groups, conf=0.95, two_sided=False):
    """Weighted error rate among selected weeks with a Korn-Graubard confidence bound (participant clusters).
    Returns est, lower, upper, number of selected participants. Deterministic: no resampling."""
    exceed, sel = np.asarray(exceed, float), np.asarray(sel, float)
    ug, inv = np.unique(groups, return_inverse=True)
    num = np.bincount(inv, weights=w * exceed * sel, minlength=len(ug))
    den = np.bincount(inv, weights=w * sel, minlength=len(ug))
    D = den.sum()
    n_part = int((den > 0).sum())
    if D <= 0 or n_part == 0:
        return np.nan, np.nan, np.nan, 0
    p = num.sum() / D
    G = len(ug)
    var = G / max(G - 1, 1) * (((num - p * den) / D) ** 2).sum()
    n_kish = den.sum() ** 2 / (den ** 2).sum()           # effective number of selected participants
    n_rows = float(sel.sum())
    n_star = min(p * (1 - p) / var, n_rows) if (var > 0 and 0 < p < 1) else n_kish
    x = p * n_star
    a = (1 - conf) / 2 if two_sided else 1 - conf
    lo = 0.0 if x <= 0 else stats.beta.ppf(a, x, n_star - x + 1)
    hi = 1.0 if x >= n_star else stats.beta.ppf(1 - a, x + 1, n_star - x)
    return float(p), float(lo), float(hi), n_part


def select_threshold(prob, exceed, w, groups, alpha, conf=0.95, min_part=50, grid=None):
    """Fixed-sequence test over a fixed grid, strictest first; returns tau (None if none admissible) and the path."""
    tau, path = None, []
    for t in grid:
        sel = prob >= t
        est, _, ub, npart = risk_bound(exceed, sel, w, groups, conf)
        if npart < min_part:
            continue
        path.append({"tau": float(t), "retention": float(np.average(sel, weights=w)), "exceed": est, "ub": ub,
                     "n_participants": npart})
        if ub <= alpha:
            tau = float(t)
        else:
            break
    return tau, path


def rule_table(rules, y, delta, w, groups, conf=0.95, min_part=50):
    """One table of every candidate rule (name -> (retained, estimate)) evaluated on the same participants."""
    rows = []
    for name, (ret, est) in rules.items():
        exc = (np.abs(est - y) > delta) | np.isnan(est)
        e, _, ub, npart = risk_bound(exc, ret, w, groups, conf)
        if npart < min_part:
            continue
        rows.append({"rule": name, "retention": float(np.average(ret, weights=w)), "exceed": e, "ub": ub,
                     "n_participants": npart})
    return rows


def best_rule(rows, alpha, names=None):
    """Highest-retention admissible rule, optionally restricted to a family (iterable of rule names)."""
    ok = [r for r in rows if r["ub"] <= alpha and (names is None or r["rule"] in names)]
    return max(ok, key=lambda r: (r["retention"], r["rule"]))["rule"] if ok else None
