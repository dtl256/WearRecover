"""Features of an incomplete week that describe where its missing time falls and who wore it, used to explain the
reliability score; and occlusion of single clock hours to see which hours the model is sensitive to."""
from __future__ import annotations

import numpy as np
import pandas as pd

T = 1440
NIGHT = np.r_[0:360, 1320:1440]   # 22:00-06:00
DAY = np.arange(480, 1200)        # 08:00-20:00

FEATURES = {
    "frac_missing": "Fraction of the week unobserved",
    "miss_share_day": "Share of missing minutes between 08:00 and 20:00",
    "miss_share_night": "Share of missing minutes between 22:00 and 06:00",
    "exp_steps_missed": "Expected share of weekly steps in unobserved minutes",
    "n_days_lt1h": "Days with less than 1 h observed",
    "longest_gap_h": "Longest unobserved run, hours",
    "obs_rate": "Observed step rate, steps/day",
    "day_cv": "Day-to-day variation in fully observed days",
    "age": "Age, years",
    "female": "Female",
    "bmi": "Body mass index",
}


def _longest_run(miss_flat: np.ndarray) -> np.ndarray:
    out = np.zeros(len(miss_flat))
    for i, r in enumerate(miss_flat):
        if r.any():
            d = np.diff(np.concatenate([[0], r.astype(np.int8), [0]]))
            out[i] = (np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max()
    return out


def week_features(x: np.ndarray, m: np.ndarray, df: pd.DataFrame) -> pd.DataFrame:
    """x steps (B,7,1440), m observed (B,7,1440), df participant rows aligned with x.
    Every feature uses only the observed part of the week, except none: the true share of steps missed is
    returned separately by true_steps_missed()."""
    miss = ~m
    nmiss = miss.sum((1, 2)).astype(float)
    obs_steps = np.where(m, x, 0.0)
    # each participant's typical step profile by minute of day, averaged over the days on which it was observed
    nobs = m.sum(1)
    prof = np.where(nobs > 0, obs_steps.sum(1) / np.maximum(nobs, 1), np.nan)
    # fill minutes never observed with the participant's mean observed rate in the same hour, else overall rate
    rate = obs_steps.sum((1, 2)) / np.maximum(m.sum((1, 2)), 1)
    hp = pd.DataFrame(prof).T.groupby(np.arange(T) // 60).transform("mean").T.values
    prof = np.where(np.isnan(prof), hp, prof)
    prof = np.where(np.isnan(prof), rate[:, None], prof)
    exp_missed = (miss * prof[:, None, :]).sum((1, 2))
    exp_total = 7 * prof.sum(1)
    per_day_obs = m.sum(2)
    full = per_day_obs >= 1368
    day_steps = obs_steps.sum(2)
    ds = np.where(full, day_steps, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        cv = np.nanstd(ds, 1) / np.nanmean(ds, 1)
    cv[full.sum(1) < 2] = np.nan
    return pd.DataFrame({
        "frac_missing": nmiss / (7 * T),
        "miss_share_day": np.where(nmiss > 0, miss[:, :, DAY].sum((1, 2)) / np.maximum(nmiss, 1), np.nan),
        "miss_share_night": np.where(nmiss > 0, miss[:, :, NIGHT].sum((1, 2)) / np.maximum(nmiss, 1), np.nan),
        "exp_steps_missed": np.where(exp_total > 0, exp_missed / exp_total, np.nan),
        "n_days_lt1h": (per_day_obs < 60).sum(1),
        "longest_gap_h": _longest_run(miss.reshape(len(m), -1)) / 60,
        "obs_rate": rate * T,
        "day_cv": cv,
        "age": df.age.values.astype(float),
        "female": df.female.values.astype(float),
        "bmi": df.BMXBMI.values.astype(float),
    })


def true_steps_missed(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    tot = x.sum((1, 2))
    return np.where(tot > 0, np.where(~m, x, 0).sum((1, 2)) / np.maximum(tot, 1), np.nan)


def where_missing(f: pd.DataFrame) -> np.ndarray:
    """Dominant location of the missing time of a week."""
    lab = np.full(len(f), "Mixed", dtype=object)
    lab[f.n_days_lt1h.values >= 1] = "Whole days"
    lab[(f.n_days_lt1h.values == 0) & (f.miss_share_night.values > 0.6)] = "Mostly night"
    lab[(f.n_days_lt1h.values == 0) & (f.miss_share_day.values > 0.6)] = "Mostly daytime"
    lab[f.frac_missing.values <= 0] = "Complete"
    return lab


def occlusion(pr, x, m, df, hours=range(24)):
    """Remove one clock hour on every day in addition to the real missing time, and record how the WearRecover
    and gradient-boosted predictive distributions change. Returns one row per participant and hour."""
    base = pr.run(x, m, df, with_model_free=False)
    rows = []
    for h in [None, *hours]:
        mm = m.copy()
        if h is not None:
            mm[:, :, h * 60:(h + 1) * 60] = False
        r = base if h is None else pr.run(x, mm, df, with_model_free=False)
        for mod in ["WR", "GBM"]:
            rows.append(pd.DataFrame({
                "idx": np.arange(len(x)), "hour": -1 if h is None else h, "model": mod,
                "width90": r[f"{mod}_s_q95"].values - r[f"{mod}_s_q05"].values,
                "median": r[f"{mod}_s_q50"].values,
                "hour_steps": 0.0 if h is None else np.where(m[:, :, h * 60:(h + 1) * 60], x[:, :, h * 60:(h + 1) * 60], 0).sum((1, 2)) / 7,
                "hour_obs": 0.0 if h is None else (m[:, :, h * 60:(h + 1) * 60]).mean((1, 2)),
            }))
    return pd.concat(rows, ignore_index=True)
