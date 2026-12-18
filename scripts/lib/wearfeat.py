"""Inclusion rules and wear-structure features computed from an observed-wear mask (B,7,1440)."""
from __future__ import annotations

import numpy as np

T = 1440
PERIODS = {"night": (0, 360), "morning": (360, 720), "afternoon": (720, 1080), "evening": (1080, 1440)}


def rule_pass(m: np.ndarray, rule: dict) -> np.ndarray:
    per_day = m.sum(2)
    kind = rule["kind"]
    if kind == "valid_day":
        return (per_day >= rule["min_minutes"]).sum(1) >= rule["min_days"]
    if kind == "ukb":
        hours = m.reshape(m.shape[0], 7, 24, 60).any(3).any(1).all(1)
        return (per_day.sum(1) >= rule["min_hours_total"] * 60) & hours
    if kind == "any":
        return per_day.sum(1) > 0
    raise ValueError(kind)


def _gaps(row: np.ndarray):
    """Lengths of runs of unobserved minutes in a flattened week."""
    miss = ~row
    if not miss.any():
        return np.zeros(0, int)
    d = np.diff(np.concatenate([[0], miss.astype(int), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return ends - starts


def wear_features(m: np.ndarray, dow: np.ndarray | None = None) -> dict:
    B = m.shape[0]
    per_day = m.sum(2).astype(float)
    feats = {
        "wear_min_per_day": per_day.mean(1),
        "frac_observed": per_day.sum(1) / (7 * T),
        "n_days_ge10h": (per_day >= 600).sum(1),
        "n_days_ge1368": (per_day >= 1368).sum(1),
        "n_zero_days": (per_day == 0).sum(1),
    }
    for k, (a, b) in PERIODS.items():
        feats[f"cover_{k}"] = m[:, :, a:b].mean((1, 2))
    longest = np.zeros(B)
    ngaps = np.zeros(B)
    for i in range(B):
        g = _gaps(m[i].ravel())
        g = g[g >= 10]  # ignore isolated flagged minutes
        longest[i] = g.max() if len(g) else 0
        ngaps[i] = len(g)
    feats["longest_gap_min"] = longest
    feats["n_gaps_ge10min"] = ngaps
    x = np.arange(7) - 3.0
    feats["wear_slope_min_per_day"] = (per_day * x).sum(1) / (x ** 2).sum()
    if dow is not None:
        wk = np.isin(dow, [1, 7])
        feats["cover_weekend"] = np.where(wk.sum(1) > 0, (per_day * wk).sum(1) / np.maximum(wk.sum(1), 1) / T, np.nan)
    return feats
