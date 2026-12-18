"""Missingness structures applied to complete reference weeks. True = observed minute.

M1 random minutes, M2 contiguous gaps (1-12 h), M3 the same time-of-day window removed every day,
M4 whole days (later days more likely) plus a trailing partial day, M5 empirical masks copied from
real participants with incomplete wear, M6 activity-dependent removal (not at random),
M7 consumer-grade wear (heavy, day- and night-structured missingness).
"""
from __future__ import annotations

import numpy as np

D, T = 7, 1440
WEEK = D * T
PERIOD_START = {"night": 0, "morning": 360, "afternoon": 720, "evening": 1080}


def m1_random(rng, n, f):
    m = np.ones((n, WEEK), bool)
    k = int(round(f * WEEK))
    for i in range(n):
        m[i, rng.choice(WEEK, k, replace=False)] = False
    return m.reshape(n, D, T)


def m2_gaps(rng, n, f, min_len=60, max_len=720):
    m = np.ones((n, WEEK), bool)
    k = int(round(f * WEEK))
    for i in range(n):
        removed = 0
        while removed < k:
            L = int(rng.integers(min_len, max_len + 1))
            L = min(L, k - removed) if k - removed < min_len else L
            s = int(rng.integers(0, WEEK - L + 1))
            seg = m[i, s:s + L]
            removed += int(seg.sum())
            seg[:] = False
        # trim overshoot by restoring minutes at the edge of the last gap
        over = removed - k
        if over > 0:
            idx = np.flatnonzero(~m[i])
            m[i, idx[-over:]] = True
    return m.reshape(n, D, T)


def m3_period(rng, n, f, period=None):
    m = np.ones((n, D, T), bool)
    L = int(round(f * T))
    names = list(PERIOD_START)
    for i in range(n):
        s = PERIOD_START[period or names[rng.integers(0, 4)]]
        idx = (s + np.arange(L)) % T
        m[i][:, idx] = False
    return m


def m4_days(rng, n, f):
    m = np.ones((n, WEEK), bool)
    k = int(round(f * WEEK))
    full, rem = divmod(k, T)
    w = np.arange(1, D + 1, dtype=float)
    for i in range(n):
        days = rng.choice(D, size=min(full + (rem > 0), D), replace=False, p=w / w.sum())
        days = sorted(days, key=lambda d: -d)
        for j, d in enumerate(days):
            if j < full:
                m[i, d * T:(d + 1) * T] = False
            else:  # partial day: stopped wearing part-way through
                m[i, (d + 1) * T - rem:(d + 1) * T] = False
    return m.reshape(n, D, T)


def m5_empirical(rng, n, donor_masks, donor_strata=None, target_strata=None):
    """Copy observed-wear masks of real incomplete participants (optionally matched on stratum)."""
    out = np.empty((n, D, T), bool)
    if donor_strata is None or target_strata is None:
        pick = rng.integers(0, len(donor_masks), n)
        return donor_masks[pick].copy()
    for i in range(n):
        pool = np.flatnonzero(donor_strata == target_strata[i])
        if len(pool) == 0:
            pool = np.arange(len(donor_masks))
        out[i] = donor_masks[pool[rng.integers(0, len(pool))]]
    return out


def m6_mnar(rng, x, f, block=60, strength=2.0):
    """Remove 1-h blocks with probability increasing in their step count (device off when active)."""
    n = x.shape[0]
    xb = x.reshape(n, WEEK // block, block).sum(2)
    m = np.ones((n, WEEK // block), bool)
    k = int(round(f * WEEK / block))
    for i in range(n):
        s = np.log1p(xb[i])
        w = np.exp(strength * (s - s.max()))
        w = w / w.sum()
        nz = int((w > 0).sum())
        m[i, rng.choice(WEEK // block, min(k, nz), replace=False, p=w)] = False
    return np.repeat(m, block, axis=1).reshape(n, D, T)


def m7_consumer(rng, n, p_night=0.6, p_day=0.15, p_day_step=0.03, p_gap=0.3, gap_max=240):
    """Consumer-device wear: nights mostly off, some whole days off, occasional daytime gaps.
    The defaults are the training generator; other values give wear outside the training range."""
    m = np.ones((n, D, T), bool)
    for i in range(n):
        night_off = rng.random() < p_night
        for d in range(D):
            if rng.random() < p_day + p_day_step * d:
                m[i, d] = False
                continue
            if night_off:
                s = int(rng.integers(1260, 1440))
                e = int(rng.integers(300, 480))
                m[i, d, s:] = False
                m[i, d, :e] = False
            if rng.random() < p_gap:
                L = int(rng.integers(30, gap_max))
                st = int(rng.integers(480, 1200))
                m[i, d, st:st + L] = False
    return m


def make_masks(rng, kind, x=None, n=None, f=None, **kw):
    n = n if n is not None else x.shape[0]
    if kind == "M1":
        return m1_random(rng, n, f)
    if kind == "M2":
        return m2_gaps(rng, n, f)
    if kind == "M3":
        return m3_period(rng, n, f, kw.get("period"))
    if kind == "M4":
        return m4_days(rng, n, f)
    if kind == "M5":
        return m5_empirical(rng, n, kw["donor_masks"], kw.get("donor_strata"), kw.get("target_strata"))
    if kind == "M6":
        return m6_mnar(rng, x, f)
    if kind == "M7":
        return m7_consumer(rng, n, **kw)
    raise ValueError(kind)
