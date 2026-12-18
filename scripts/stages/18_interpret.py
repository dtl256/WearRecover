"""What the reliability score responds to, how it differs from wear time, and whom it retains.

1. Tree SHAP of a gradient-boosted model that reproduces the calibrated probability from features of the week,
   and of a model for the actual error, so the two sets of drivers can be compared.
2. Retention and error by the criterion and by the best wear-time rule in strata of equal wear time, by where
   the missing time falls; and the weeks on which the two disagree.
3. Participant-level retention by true activity level, day-to-day consistency and income.
4. Occlusion of single clock hours in the WearRecover and gradient-boosted predictive distributions."""
from __future__ import annotations

import argparse
import time
import pickle
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.data import load_arrays  # noqa: E402
from lib.evalrel import apply, threshold_rules  # noqa: E402
from lib.interpret import FEATURES, occlusion, true_steps_missed, week_features, where_missing  # noqa: E402
from lib.repro import load_config, p, set_global_seed, write_json, write_provenance  # noqa: E402

STAGE = "18_interpret"
WBINS = [0, 0.02, 0.05, 0.10, 0.20, 1.0]
WLAB = ["<2%", "2-5%", "5-10%", "10-20%", ">=20%"]


def load_set(path):
    z = np.load(path)
    m = np.unpackbits(z["bits"], axis=1)[:, :7 * 1440].astype(bool).reshape(-1, 7, 1440)
    return z["rows"], z["rep"], m


def wavg(v, w):
    v, w = np.asarray(v, float), np.asarray(w, float)
    ok = ~np.isnan(v)
    return float(np.average(v[ok], weights=w[ok])) if ok.any() else np.nan


def shap_model(F, y, w, groups, seed, binary=False):
    """Participant-grouped cross-validated fit, then Tree SHAP on a fit to all weeks."""
    prm = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=40, subsample=0.8,
               subsample_freq=1, colsample_bytree=0.9, random_state=seed, verbose=-1, n_jobs=16)
    M = lgb.LGBMClassifier if binary else lgb.LGBMRegressor
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(F, y, groups):
        mdl = M(**prm).fit(F.iloc[tr], y[tr], sample_weight=w[tr])
        pred[te] = mdl.predict_proba(F.iloc[te])[:, 1] if binary else mdl.predict(F.iloc[te])
    fit = roc_auc_score(y, pred, sample_weight=w) if binary else r2_score(y, pred, sample_weight=w)
    mdl = M(**prm).fit(F, y, sample_weight=w)
    contrib = mdl.booster_.predict(F, pred_contrib=True)[:, :-1]
    return fit, pd.DataFrame(contrib, columns=F.columns)


def dependence(F, S, w, feats, nb=10):
    rows = []
    for f in feats:
        v = F[f].values
        ok = ~np.isnan(v)
        q = pd.qcut(v[ok], nb, duplicates="drop")
        d = pd.DataFrame({"x": v[ok], "s": S[f].values[ok], "w": w[ok], "b": q})
        for b, g in d.groupby("b", observed=True):
            rows.append({"feature": f, "x": wavg(g.x, g.w), "shap": wavg(g.s, g.w), "n": len(g)})
    return pd.DataFrame(rows)


def boot_ci(fn, groups, rng, B=1000):
    """Percentile 95% CI of a statistic over participant bootstrap resamples; fn takes row indices."""
    ug, inv = np.unique(groups, return_inverse=True)
    rows_of = [np.flatnonzero(inv == i) for i in range(len(ug))]
    vals = [fn(np.concatenate([rows_of[j] for j in rng.integers(0, len(ug), len(ug))])) for _ in range(B)]
    return [float(v) for v in np.nanpercentile(np.array(vals, float), [2.5, 97.5], axis=0).T.ravel()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, default=7)
    ap.add_argument("--n-occl", type=int, default=1000)
    a = ap.parse_args()
    T0 = time.time()
    cfg = load_config()
    set_global_seed(cfg["seed"])
    other, delta = 15 - a.dev, cfg["targets"]["delta_steps"]
    key = f"steps_d{delta}_a{cfg['targets']['alpha']}"
    proc = p(cfg["paths"]["processed"])
    out = p("results") / STAGE / f"dev{a.dev}"
    out.mkdir(parents=True, exist_ok=True)
    part = pd.read_csv(proc / "participants.tsv", sep="\t").set_index("row", drop=False)
    test = pd.read_parquet(proc / "preds" / f"dev{a.dev}_c{other}_test_M5.parquet")
    rows, rep, m = load_set(proc / "masks" / f"c{other}_test_M5.npz")
    assert (rows == test.row.values).all() and (rep == test.rep.values).all()
    steps_all = load_arrays(cfg)["steps"]
    x = steps_all[rows]
    df = part.loc[rows]
    w = df.w_ref.values
    calibs = pickle.load(open(proc / "models" / f"dev{a.dev}" / "calibrators.pkl", "rb"))
    cb = calibs[("WR", key)]
    _, med, score, sel = apply(test, "WR", "steps", delta, cb)
    prob = cb["iso"].predict(score)
    y = test.true_steps.values
    err = np.abs(med - y) > delta
    summ = pd.read_csv(p("results") / f"09_reliability/dev{a.dev}/test_summary.tsv", sep="\t")
    best = summ[(summ.setting == key) & summ.method.str.startswith("Best wear-time rule")].method.iloc[0]
    best = best[best.index("(") + 1:-1]
    rsel, rest = threshold_rules(test, "steps")[best]
    rerr = np.abs(rest - y) > delta

    print("F = week_features(x,", round(time.time() - T0), flush=True)
    F = week_features(x, m, df)
    F["true_steps_missed"] = true_steps_missed(x, m)
    F["where"] = where_missing(F)
    inc = F.frac_missing.values > 0
    X = F.loc[inc, list(FEATURES)]
    g = test.row.values[inc]
    res = {"best_rule": best, "n_weeks": int(len(F)), "n_incomplete": int(inc.sum())}

    print("# 1. drivers", round(time.time() - T0), flush=True)
    # 1. drivers of the calibrated probability and of the actual error
    imp = []
    for tgt, yy, binary in [("probability", prob[inc], False), ("error", err[inc].astype(int), True)]:
        fit, S = shap_model(X, yy, w[inc], g, cfg["seed"], binary)
        res[f"fit_{tgt}"] = fit
        mabs = (S.abs() * w[inc, None]).sum() / w[inc].sum()
        imp.append(pd.DataFrame({"target": tgt, "feature": mabs.index, "label": [FEATURES[f] for f in mabs.index],
                                 "mean_abs_shap": mabs.values, "share": mabs.values / mabs.sum()}))
        dependence(X, S, w[inc], list(FEATURES)).assign(target=tgt).to_csv(out / f"shap_dependence_{tgt}.tsv",
                                                                             sep="\t", index=False)
    imp = pd.concat(imp)
    imp.to_csv(out / "shap_importance.tsv", sep="\t", index=False)
    rk = imp.pivot(index="feature", columns="target", values="mean_abs_shap").rank(ascending=False)
    res["rank_corr_prob_error"] = float(rk.corr(method="spearman").iloc[0, 1])
    # the observable expected share of steps missed against the true share
    ok = inc & ~np.isnan(F.exp_steps_missed.values)
    res["corr_expected_true_missed"] = float(np.corrcoef(F.exp_steps_missed[ok], F.true_steps_missed[ok])[0, 1])

    print("# 2. equal wear", round(time.time() - T0), flush=True)
    # 2. equal wear time: retention and error by where the missing time falls
    F["wbin"] = pd.cut(F.frac_missing, WBINS, labels=WLAB, include_lowest=True, right=False)
    tab = []
    for (wb, wh), gg in F[inc].groupby(["wbin", "where"], observed=True):
        i = gg.index.values
        if len(np.unique(test.row.values[i])) < 30:
            continue
        tab.append({"wear_bin": wb, "where": wh, "n_weeks": len(i), "true_steps_missed": wavg(F.true_steps_missed[i], w[i]),
                    "retained_wr": wavg(sel[i], w[i]), "retained_rule": wavg(rsel[i], w[i]),
                    "error_wr_all": wavg(err[i], w[i]), "error_rule_all": wavg(rerr[i], w[i]),
                    "error_wr_retained": wavg(err[i][sel[i]], w[i][sel[i]]) if sel[i].any() else np.nan,
                    "error_rule_retained": wavg(rerr[i][rsel[i]], w[i][rsel[i]]) if rsel[i].any() else np.nan})
    pd.DataFrame(tab).to_csv(out / "equal_wear.tsv", sep="\t", index=False)
    # disagreement between the criterion and the best wear-time rule
    dis = []
    for lab, mk in [("Both", sel & rsel), ("Criterion only", sel & ~rsel), ("Rule only", ~sel & rsel),
                    ("Neither", ~sel & ~rsel)]:
        dis.append({"group": lab, "share": float(w[mk].sum() / w.sum()), "n_weeks": int(mk.sum()),
                    "error_wr": wavg(err[mk], w[mk]), "error_rule": wavg(rerr[mk], w[mk]),
                    **{f: wavg(F[f][mk], w[mk]) for f in ["frac_missing", "miss_share_day", "miss_share_night",
                                                          "exp_steps_missed", "true_steps_missed", "n_days_lt1h"]}})
    pd.DataFrame(dis).to_csv(out / "disagreement.tsv", sep="\t", index=False)
    rng_b = np.random.default_rng(cfg["seed"] + 181)
    co, ro = sel & ~rsel, ~sel & rsel

    def err_pair(i):
        c, r = i[co[i]], i[ro[i]]
        return [wavg(err[c], w[c]), wavg(rerr[r], w[r])]
    res["error_criterion_only"], res["error_rule_only"] = err_pair(np.arange(len(w)))
    lo_hi = boot_ci(err_pair, test.row.values, rng_b)
    res["error_criterion_only_ci"], res["error_rule_only_ci"] = lo_hi[:2], lo_hi[2:]
    night = inc & (F["where"].values == "Mostly night") & (F.frac_missing.values >= 0.2)
    res["night20_ret_wr"], res["night20_ret_rule"] = wavg(sel[night], w[night]), wavg(rsel[night], w[night])
    res["night20_err_wr_retained"] = wavg(err[night & sel], w[night & sel])
    res["share_criterion_only"], res["share_rule_only"] = float(w[co].sum() / w.sum()), float(w[ro].sum() / w.sum())

    print("# 3. whom", round(time.time() - T0), flush=True)
    # 3. whom the criterion retains: participant-level share of retained weeks
    pp = pd.DataFrame({"row": test.row.values, "sel": sel.astype(float), "rsel": rsel.astype(float)}).groupby("row").mean()
    pi = part.loc[pp.index]
    xs = steps_all[pp.index.values]
    daily = xs.sum(2)
    pp["true_steps"], pp["true_cv"] = pi.true_steps.values, daily.std(1) / np.maximum(daily.mean(1), 1)
    pp["w"], pp["pir_group"], pp["age_group"] = pi.w_ref.values, pi.pir_group.values, pi.age_group.values
    who = []
    for var in ["true_steps", "true_cv"]:
        pp["q"] = pd.qcut(pp[var], 5, labels=[f"Q{i}" for i in range(1, 6)])
        for q, gg in pp.groupby("q", observed=True):
            who.append({"variable": var, "group": q, "mean": wavg(gg[var], gg.w), "retained_wr": wavg(gg.sel, gg.w),
                        "retained_rule": wavg(gg.rsel, gg.w), "n": len(gg)})
    for var in ["pir_group", "age_group"]:
        for q, gg in pp.groupby(var):
            who.append({"variable": var, "group": q, "mean": np.nan, "retained_wr": wavg(gg.sel, gg.w),
                        "retained_rule": wavg(gg.rsel, gg.w), "n": len(gg)})
    pd.DataFrame(who).to_csv(out / "who_retained.tsv", sep="\t", index=False)
    # retention-weighted against true mean steps by income: how selection shifts each group
    shift = []
    for q, gg in pp.groupby("pir_group"):
        shift.append({"pir_group": q, "true_mean_all": wavg(gg.true_steps, gg.w),
                      "true_mean_retained_wr": wavg(gg.true_steps, gg.w * gg.sel),
                      "true_mean_retained_rule": wavg(gg.true_steps, gg.w * gg.rsel),
                      "cv_all": wavg(gg.true_cv, gg.w), "cv_retained_wr": wavg(gg.true_cv, gg.w * gg.sel)})
    pd.DataFrame(shift).to_csv(out / "selection_shift.tsv", sep="\t", index=False)
    q5 = pd.qcut(pp.true_steps, 5, labels=False).values
    ppw, pps = pp.w.values, pp.sel.values

    def q1q5(i):
        a1, a5 = i[q5[i] == 0], i[q5[i] == 4]
        return wavg(pps[a1], ppw[a1]) - wavg(pps[a5], ppw[a5])
    res["ret_q1_minus_q5"] = q1q5(np.arange(len(pp)))
    res["ret_q1_minus_q5_ci"] = boot_ci(q1q5, pp.index.values, rng_b)
    res["corr_retained_true_steps"] = float(pp[["sel", "true_steps"]].corr(method="spearman").iloc[0, 1])
    res["corr_retained_true_cv"] = float(pp[["sel", "true_cv"]].corr(method="spearman").iloc[0, 1])

    print("# 4. occlusion", round(time.time() - T0), flush=True)
    # 4. occlusion of single clock hours (first masked week of a random subset of participants)
    if a.n_occl > 0:
        from lib.predictor import Predictor
        rng = np.random.default_rng(cfg["seed"] + 18)
        first = np.flatnonzero(test.rep.values == 0)
        pick = np.sort(rng.choice(first, min(a.n_occl, len(first)), replace=False))
        pr = Predictor(proc / "models" / f"dev{a.dev}", cfg)
        oc = occlusion(pr, x[pick], m[pick], df.iloc[pick])
        base = oc[oc.hour == -1].set_index(["idx", "model"])
        oc = oc[oc.hour >= 0].join(base[["width90", "median"]], on=["idx", "model"], rsuffix="_base")
        oc["d_width90"] = oc.width90 - oc.width90_base
        oc["d_median"] = oc["median"] - oc.median_base
        oc.to_csv(out / "occlusion_long.tsv.gz", sep="\t", index=False)
        s = oc.groupby(["model", "hour"]).agg(d_width90=("d_width90", "mean"), d_median=("d_median", "mean"),
                                              hour_steps=("hour_steps", "mean"), hour_obs=("hour_obs", "mean")).reset_index()
        s.to_csv(out / "occlusion_by_hour.tsv", sep="\t", index=False)
        for mod in ["WR", "GBM"]:
            z = s[s.model == mod]
            res[f"occl_corr_steps_{mod}"] = float(np.corrcoef(z.d_width90, z.hour_steps)[0, 1])
        res["n_occlusion"] = int(len(pick))
    write_json(res, out / "summary.json")
    print(res, flush=True)
    write_provenance(f"{STAGE}/dev{a.dev}", cfg, [proc / "preds" / f"dev{a.dev}_c{other}_test_M5.parquet"],
                     sorted(out.glob("*")))


if __name__ == "__main__":
    main()
