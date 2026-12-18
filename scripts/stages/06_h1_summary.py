"""Summaries of the structure experiment (H1) and the estimator x mask table."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.repro import load_config, p, set_global_seed, write_json, write_provenance  # noqa: E402

STAGE = "06_h1_summary"
STRUCT = ["M1", "M2", "M3", "M4"]
FEATS = ["cover_night", "cover_morning", "cover_afternoon", "cover_evening", "longest_gap_min",
         "n_gaps_ge10min", "n_zero_days", "n_days_ge10h", "wear_slope_min_per_day"]


def r2(X, y, w=None):
    """In-sample (weighted) R2 of a linear model."""
    w = np.ones(len(y)) if w is None else w
    X = np.column_stack([np.ones(len(y)), X])
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    res = y - X @ beta
    ybar = np.average(y, weights=w)
    return 1 - np.average(res ** 2, weights=w) / np.average((y - ybar) ** 2, weights=w)


def r2_cv(X, y, groups, k=5, seed=0):
    """Out-of-sample R2 with folds formed by participant."""
    X = np.column_stack([np.ones(len(y)), X])
    ug = np.unique(groups)
    fold = dict(zip(ug, np.random.default_rng(seed).permutation(len(ug)) % k))
    f = np.array([fold[g] for g in groups])
    pred = np.empty(len(y))
    for j in range(k):
        tr = f != j
        beta, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
        pred[~tr] = X[~tr] @ beta
    return 1 - ((y - pred) ** 2).mean() / y.var()


def spline_basis(f):
    knots = np.quantile(f, [0.25, 0.5, 0.75])
    return np.column_stack([f, f ** 2] + [np.clip(f - k, 0, None) ** 2 for k in knots])


def main():
    cfg = load_config()
    set_global_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"] + 6)
    out = p("results") / STAGE
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(p(cfg["paths"]["processed"]) / "h1_baseline_errors.parquet")
    dl, dc = cfg["targets"]["delta_steps"], cfg["targets"]["delta_cadence"]
    d["within_steps"] = (d.err_steps.abs() <= dl).astype(float)
    d["within_cadence"] = (d.err_cadence.abs() <= dc).astype(float)
    d["available"] = d.est_steps.notna()
    part = pd.read_csv(p(cfg["paths"]["processed"]) / "participants.tsv", sep="\t").set_index("row")
    d["w_ref"] = part.loc[d.row.values, "w_ref"].values  # weights towards all adults with a device record

    # estimator x mask table
    tab = d.groupby(["set", "estimator"]).agg(
        n=("row", "size"), available=("available", "mean"), mae_steps=("err_steps", lambda e: e.abs().mean()),
        bias_steps=("err_steps", "mean"), within500=("within_steps", "mean"),
        mae_cadence=("err_cadence", lambda e: e.abs().mean()), within5_cadence=("within_cadence", "mean"),
        frac_missing=("frac_missing", "mean")).reset_index()
    tab.to_csv(out / "estimator_by_mask.tsv", sep="\t", index=False)

    # H1: proportion within 500 steps by structure at fixed fraction (E1 rate-scaled, E2 time-of-day mean)
    rows = []
    persons = d.row.unique()
    for est in ["E1", "E2", "E4"]:
        for f in cfg["masks"]["fractions"]:
            sets = [f"h1_{s}_{int(f * 100):02d}" for s in STRUCT]
            sub = d[(d.estimator == est) & d.set.isin(sets)]
            piv = sub.pivot(index="row", columns="set", values="within_steps").reindex(persons)[sets]
            pm = piv.mean().values
            spread = pm.max() - pm.min()
            wv = part.loc[piv.index, "w_ref"].values
            pmw = np.array([np.average(piv[c].values[~np.isnan(piv[c].values)], weights=wv[~np.isnan(piv[c].values)])
                            for c in sets])
            boots = []
            P = piv.values
            for _ in range(cfg["bootstrap"] // 4):
                b = P[rng.integers(0, len(P), len(P))]
                bm = np.nanmean(b, 0)
                boots.append(bm.max() - bm.min())
            lo, hi = np.percentile(boots, [2.5, 97.5])
            maep = sub.groupby("set").err_steps.apply(lambda e: e.abs().mean()).reindex(sets).values
            rows.append({"estimator": est, "fraction_missing": f, **{f"within500_{s}": v for s, v in zip(STRUCT, pm)},
                         **{f"mae_{s}": v for s, v in zip(STRUCT, maep)},
                         **{f"within500w_{s}": v for s, v in zip(STRUCT, pmw)},
                         "spread_weighted_pp": 100 * (pmw.max() - pmw.min()),
                         "spread_pp": 100 * spread, "spread_lo": 100 * lo, "spread_hi": 100 * hi,
                         "meets_10pp": bool(100 * spread >= 10)})
    h1 = pd.DataFrame(rows)
    h1.to_csv(out / "h1_structure_contrast.tsv", sep="\t", index=False)

    # Incremental variance explained by structure beyond missing fraction (real empirical masks)
    inc = []
    for est in ["E1", "E2", "VD600"]:
        for setname in ["h1_M5", "pooled_M1-M4"]:
            if setname == "h1_M5":
                sub = d[(d.estimator == est) & (d.set == "h1_M5")].dropna(subset=["err_steps"])
            else:
                sub = d[(d.estimator == est) & d.set.str.match(r"h1_M[1-4]_")].dropna(subset=["err_steps"])
            y = np.log1p(sub.err_steps.abs().values)
            f = sub.frac_missing.values
            Xf, Xs = spline_basis(f), np.column_stack([spline_basis(f), sub[FEATS].values])
            r_frac, r_full = r2(Xf, y), r2(Xs, y)
            wv = sub.w_ref.values
            g = sub.row.values
            inc.append({"estimator": est, "masks": setname, "n": len(sub), "outcome": "log(1 + absolute error)",
                        "r2_fraction_only": r_frac, "r2_fraction_plus_structure": r_full, "delta_r2": r_full - r_frac,
                        "delta_r2_weighted": r2(Xs, y, wv) - r2(Xf, y, wv),
                        "r2_fraction_only_cv": r2_cv(Xf, y, g), "delta_r2_cv": r2_cv(Xs, y, g) - r2_cv(Xf, y, g)})
    inc = pd.DataFrame(inc)
    inc.to_csv(out / "h1_incremental_r2.tsv", sep="\t", index=False)
    gate = {"G3_H1_met_E2": bool(h1[h1.estimator == "E2"].meets_10pp.any()),
            "fractions_meeting_E2": h1[(h1.estimator == "E2") & h1.meets_10pp].fraction_missing.tolist()}
    write_json(gate, out / "gate_G3.json")
    print(h1[["estimator", "fraction_missing", "spread_pp", "spread_lo", "spread_hi"]].to_string())
    print(inc.to_string())
    print(tab[tab.set.isin(["h1_M5", "h1_M7"])].to_string())
    write_provenance(STAGE, cfg, [p(cfg["paths"]["processed"]) / "h1_baseline_errors.parquet"],
                     [out / "estimator_by_mask.tsv", out / "h1_structure_contrast.tsv", out / "h1_incremental_r2.tsv"],
                     extra=gate)


if __name__ == "__main__":
    main()
