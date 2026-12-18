"""Design-based estimation for NHANES (stratified, clustered, weighted) by Taylor linearisation.

Every estimator returns (estimate, influence vector); the variance is computed from the influence
vector's PSU totals within strata, so paired contrasts (two methods on the same people) and
age-standardised contrasts keep their correlation. Domains are handled by zero-weighting, never by
dropping rows, so the full design is retained.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

STD_POP_2000 = {"20-39": 77670618 / 195850985, "40-59": 72816615 / 195850985,
                "60+": 45363752 / 195850985}  # US 2000 standard population, adults >=20 (NCHS)


class Design:
    def __init__(self, w, strata, psu):
        self.w = np.asarray(w, float)
        self.strata = np.asarray(strata)
        self.psu = np.asarray(psu)
        key = np.char.add(self.strata.astype(str), np.char.add("_", self.psu.astype(str)))
        self._psu_codes, self._psu_idx = np.unique(key, return_inverse=True)
        self._psu_stratum = np.array([k.split("_")[0] for k in self._psu_codes])
        self.df = len(self._psu_codes) - len(np.unique(self._psu_stratum))

    def var(self, infl):
        infl = np.nan_to_num(np.asarray(infl, float))
        tot = np.bincount(self._psu_idx, weights=infl, minlength=len(self._psu_codes))
        v = 0.0
        for h in np.unique(self._psu_stratum):
            t = tot[self._psu_stratum == h]
            nh = len(t)
            if nh > 1:
                v += nh / (nh - 1) * ((t - t.mean()) ** 2).sum()
        return v

    def ci(self, est, infl, level=0.95):
        se = np.sqrt(self.var(infl))
        tq = stats.t.ppf(0.5 + level / 2, self.df)
        return est, se, est - tq * se, est + tq * se

    # -- estimators ---------------------------------------------------------------------------
    def mean(self, y, domain=None, extra_w=None):
        y = np.asarray(y, float)
        dom = np.ones_like(y, bool) if domain is None else np.asarray(domain, bool)
        dom = dom & ~np.isnan(y)
        w = self.w * (1 if extra_w is None else np.asarray(extra_w, float)) * dom
        W = w.sum()
        est = (w * np.nan_to_num(y)).sum() / W
        infl = w * (np.nan_to_num(y) - est) / W
        return est, infl

    def age_std_mean(self, y, age_group, domain=None, extra_w=None, std=STD_POP_2000):
        est, infl = 0.0, 0.0
        dom = np.ones(len(y), bool) if domain is None else np.asarray(domain, bool)
        for g, s in std.items():
            e, i = self.mean(y, dom & (np.asarray(age_group) == g), extra_w)
            est += s * e
            infl = infl + s * i
        return est, infl

    def gap(self, y, group, hi, lo, age_group, domain=None, extra_w=None):
        """Age-standardised difference mean(group==hi) - mean(group==lo)."""
        group = np.asarray(group)
        dom = np.ones(len(y), bool) if domain is None else np.asarray(domain, bool)
        eh, ih = self.age_std_mean(y, age_group, dom & (group == hi), extra_w)
        el, il = self.age_std_mean(y, age_group, dom & (group == lo), extra_w)
        return eh - el, ih - il


def rubin(ests, variances, df_complete):
    """Rubin's rules for m imputations. Returns est, se, lo, hi."""
    ests, variances = np.asarray(ests), np.asarray(variances)
    m = len(ests)
    q = ests.mean()
    u = variances.mean()
    b = ests.var(ddof=1) if m > 1 else 0.0
    t = u + (1 + 1 / m) * b
    if b > 0:
        r = (1 + 1 / m) * b / u
        df_m = (m - 1) * (1 + 1 / r) ** 2
        df_obs = (df_complete + 1) / (df_complete + 3) * df_complete * (1 - (1 + 1 / m) * b / t)
        df = 1 / (1 / df_m + 1 / df_obs)
    else:
        df = df_complete
    se = np.sqrt(t)
    tq = stats.t.ppf(0.975, df)
    return q, se, q - tq * se, q + tq * se
