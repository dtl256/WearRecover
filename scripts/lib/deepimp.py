"""Inputs and weekly estimates for general-purpose deep imputation models (SAITS, CSDI) on the same
information WearRecover receives. A week is split into periods; the first channel (log steps in the period)
is observed only when every minute of the period is observed and is the channel the models impute. The other
channels are always observed: fraction of minutes observed, log steps in the observed minutes, log
same-time-of-day imputation and log population curve."""
from __future__ import annotations

import numpy as np

from .estimators import impute_time_of_day, observed
from .runest import curves_for

N_CH = 5


def period_features(x, m, strata, curves, period=15, target="linear"):
    """x, m: (B,7,1440). Returns X_ori (B,T,5) float32 with the complete-week target, the observed mask of
    channel 0 (B,T) and the raw per-period quantities needed to rebuild the week. The target channel is either
    steps in the period ("linear", so that a squared-error fit estimates the mean that weekly sums need) or
    log1p steps ("log")."""
    B = len(x)
    nb = 1440 // period
    o = observed(x, m)
    pc = curves_for(strata, curves)
    x2 = impute_time_of_day(x, m, pc, "mean")
    rs = lambda a: a.reshape(B, 7 * nb, period)  # noqa: E731
    full = rs(m).all(2)
    frac = rs(m).mean(2)
    obs_sum = rs(o).sum(2)
    tgt = rs(x).sum(2)
    t0 = np.log1p(tgt) if target == "log" else tgt
    feats = np.stack([t0, frac, np.log1p(obs_sum), np.log1p(rs(x2).sum(2)),
                      np.log1p(np.tile(pc.reshape(B, nb, period).sum(2), (1, 7)))], -1).astype(np.float32)
    return feats, full, frac.astype(np.float32), obs_sum.astype(np.float32)


class Scaler:
    def __init__(self, X):
        self.mu = X.reshape(-1, X.shape[-1]).mean(0)
        self.sd = X.reshape(-1, X.shape[-1]).std(0) + 1e-6

    def fwd(self, X):
        return ((X - self.mu) / self.sd).astype(np.float32)

    def inv0(self, z):
        return z * self.sd[0] + self.mu[0]


def model_input(feats, full, scaler):
    """Standardized input with channel 0 hidden (NaN) wherever the period is not fully observed."""
    X = scaler.fwd(feats)
    X[..., 0] = np.where(full, X[..., 0], np.nan)
    return X


def weekly_steps(z0, full, frac, obs_sum, feats, scaler, target="linear"):
    """Rebuild weekly mean daily steps from imputed channel 0 (standardized; shape (...,T)). Fully observed
    periods keep their observed steps; other periods add the imputed steps for their unobserved fraction."""
    inv = np.expm1 if target == "log" else (lambda v: v)
    pred = np.clip(inv(scaler.inv0(z0)), 0, None)
    obs_tot = inv(feats[..., 0])
    per = np.where(full, obs_tot, obs_sum + pred * (1 - frac))
    return per.sum(-1) / 7
