"""Model-free estimators of mean daily steps and peak 30-min cadence from an incomplete week.

All functions take x (B,7,1440) true steps and m (B,7,1440) observed mask; only x*m is used.
Imputing estimators return the completed week so that both outcomes can be computed from it.
"""
from __future__ import annotations

import numpy as np

T = 1440
BIN = 15
NB = T // BIN


def observed(x, m):
    return np.where(m, x, 0.0).astype(np.float32)


def e0_observed_sum(x, m):
    return observed(x, m).sum((1, 2)) / x.shape[1]


def e1_rate_scaled(x, m):
    o = observed(x, m).sum((1, 2))
    n = m.sum((1, 2))
    return np.where(n > 0, o / np.maximum(n, 1) * T, np.nan)


def valid_day_mean(x, m, min_minutes):
    """Mean of observed daily totals over days with >= min_minutes observed; also the number of such days."""
    daily = observed(x, m).sum(2)
    valid = m.sum(2) >= min_minutes
    nv = valid.sum(1)
    est = np.where(nv > 0, (daily * valid).sum(1) / np.maximum(nv, 1), np.nan)
    return est, nv


def _pop_scaled(o, m, pop_curve):
    """Population minute curve (B,1440) scaled to the person's level over observed minutes."""
    exp_obs = (pop_curve[:, None, :] * m).sum((1, 2))
    ratio = np.where(exp_obs > 0, o.sum((1, 2)) / np.maximum(exp_obs, 1e-6), 1.0)
    return pop_curve * ratio[:, None]


def impute_time_of_day(x, m, pop_curve, stat="mean"):
    """Person-specific same-minute imputation across days (UK Biobank style), with 15-min-bin
    and population-curve fall-backs for minutes never observed."""
    o = observed(x, m)
    cnt = m.sum(1)
    if stat == "mean":
        minute = np.where(cnt > 0, o.sum(1) / np.maximum(cnt, 1), np.nan)
    else:
        tmp = np.where(m, x, np.nan)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                minute = np.nanmedian(tmp, axis=1)
    b_sum = o.sum(1).reshape(-1, NB, BIN).sum(2)
    b_cnt = cnt.reshape(-1, NB, BIN).sum(2)
    b_rate = np.where(b_cnt > 0, b_sum / np.maximum(b_cnt, 1), np.nan)
    b_rate = np.repeat(b_rate, BIN, axis=1)
    pop = _pop_scaled(o, m, pop_curve)
    fill = np.where(np.isnan(minute), np.where(np.isnan(b_rate), pop, b_rate), minute)
    return np.where(m, x, fill[:, None, :]).astype(np.float32)


def impute_eb(x, m, pop_curve, k=30.0):
    """Empirical-Bayes shrinkage of the person's 15-min-bin rate towards the scaled population curve."""
    o = observed(x, m)
    b_sum = o.sum(1).reshape(-1, NB, BIN).sum(2)
    b_cnt = m.sum(1).reshape(-1, NB, BIN).sum(2)
    pop = _pop_scaled(o, m, pop_curve).reshape(-1, NB, BIN).mean(2)
    rate = (b_sum + k * pop) / (b_cnt + k)
    fill = np.repeat(rate, BIN, axis=1)
    return np.where(m, x, fill[:, None, :]).astype(np.float32)


def outcomes(xc):
    from .data import peak30
    return xc.sum((1, 2)) / xc.shape[1], peak30(xc)


def hot_deck(x, m, donor_days, donor_strata, target_strata, rng, n_draws=5, k_nn=10, chunk=4096):
    """Nearest-neighbour hot-deck: each incomplete day borrows its missing minutes from a complete donor
    day of the same age-sex stratum that is closest on the observed 15-min-bin profile (distance over
    observed bins only). Returns (B, n_draws) estimates of mean daily steps and peak cadence."""
    from .data import peak30
    B, D, _ = x.shape
    o = observed(x, m)
    dbin = donor_days.reshape(len(donor_days), NB, BIN).sum(2).astype(np.float32)
    dsq = dbin ** 2
    inc_b, inc_d = np.nonzero(~m.all(2))
    weeks = np.repeat(o[:, None], n_draws, 1)  # (B, n_draws, 7, 1440)
    for a in range(0, len(inc_b), chunk):
        bi, di = inc_b[a:a + chunk], inc_d[a:a + chunk]
        md = m[bi, di]
        wb = md.reshape(-1, NB, BIN).mean(2).astype(np.float32)
        ob = o[bi, di].reshape(-1, NB, BIN).sum(2)
        # sum_b 1[wb>0] (wb*pb - ob)^2 = sum (wb^2 1) pb^2 - 2 sum (wb ob) pb + const
        on = (wb > 0).astype(np.float32)
        dist = (wb ** 2 * on) @ dsq.T - 2 * (wb * ob * on) @ dbin.T
        dist += 1e12 * (target_strata[bi][:, None] != donor_strata[None, :])
        nn = np.argpartition(dist, k_nn, axis=1)[:, :k_nn]
        pick = nn[np.arange(len(bi))[:, None], rng.integers(0, k_nn, (len(bi), n_draws))]
        for j in range(n_draws):
            fill = donor_days[pick[:, j]]
            cur = weeks[bi, j, di]
            weeks[bi, j, di] = np.where(md, cur, fill)
    s = weeks.sum((2, 3)) / D
    c = np.stack([peak30(weeks[:, j]) for j in range(n_draws)], 1)
    return s.astype(np.float32), c.astype(np.float32)
