"""H3 semi-synthetic experiment. The reference cohort (both cycles), weighted by survey weight x inverse
propensity of complete wear, is a pseudo-population whose national mean and age-standardised income gap
are known. Each replicate resamples PSUs within strata, imposes a missingness scenario, and estimates the
two quantities with P1-P7 (and P6g/P7g with gradient-boosted quantiles). Each participant is predicted by the
model developed on the other cycle. Every single-value approach is also evaluated with the true complete-week
values of the same selected people ("|true"), which splits its bias into selection and prediction parts.
The known quantities are those of the weighted reference population, not of the US population."""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.data import load_arrays  # noqa: E402
from lib.estimators import hot_deck  # noqa: E402
from lib.evalrel import apply  # noqa: E402
from lib.masks import make_masks  # noqa: E402
from lib.popmethods import estimate_all  # noqa: E402
from lib.predictor import Predictor  # noqa: E402
from lib.repro import load_config, p, set_global_seed, write_json, write_provenance  # noqa: E402
from lib.runest import stratum_labels  # noqa: E402
from lib.survey import Design  # noqa: E402

STAGE = "11_semisynthetic"
SCEN = {"empirical": "Real wear patterns, no group difference",
        "income": "Lower-income participants wear the device less",
        "activity": "Less active participants wear the device less",
        "consumer": "Consumer-grade wear, heavier in lower-income participants",
        "unseen": "Heavier consumer-grade wear outside the training range, heavier in less active participants",
        "active": "Real wear patterns plus removal of 10% of the week in the most active hours (not at random)"}


def scenario_masks(rng, scen, df, x, donors):
    n = len(df)
    m5 = np.empty((n, 7, 1440), bool)
    for c in [7, 8]:
        t = (df.cycle_pn == c).values
        dm, ds = donors[c]
        m5[t] = make_masks(rng, "M5", n=int(t.sum()), donor_masks=dm, donor_strata=ds,
                           target_strata=stratum_labels(df[t]))
    if scen == "empirical":
        return m5
    if scen == "active":
        return m5 & make_masks(rng, "M6", x=x, f=0.1)
    if scen == "unseen":
        heavy = make_masks(rng, "M7", n=n, p_night=0.9, p_day=0.25, p_day_step=0.05, p_gap=0.6, gap_max=360)
        low_act = (df.activity_tertile.values == 0)
        extra = make_masks(rng, "M4", n=n, f=0.2)
        return np.where(low_act[:, None, None], heavy & extra, heavy)
    heavy = make_masks(rng, "M7", n=n)
    if scen == "income":
        pr = np.select([df.pir_group == "<=1.3", df.pir_group == ">=3.5"], [0.40, 0.10], 0.25)
    elif scen == "activity":
        tert = df.activity_tertile.values
        pr = np.choose(tert, [0.45, 0.25, 0.10])
    else:  # consumer
        low = (df.pir_group == "<=1.3").values
        extra = make_masks(rng, "M4", n=n, f=0.2)
        heavy = np.where(low[:, None, None], heavy & extra, heavy)
        return heavy
    use = rng.random(n) < pr
    return np.where(use[:, None, None], heavy, m5)


def resample(rng, df):
    """PSU bootstrap within strata; duplicated PSUs become distinct PSUs."""
    parts = []
    for h, g in df.groupby("stratum"):
        psus = g.psu.unique()
        pick = rng.choice(psus, len(psus), replace=True)
        for j, u in enumerate(pick):
            s = g[g.psu == u].copy()
            s["psu"] = f"{u}_{j}"
            parts.append(s)
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="empirical")
    ap.add_argument("--reps", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config()
    set_global_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"] + 11 + list(SCEN).index(a.scenario))
    reps = a.reps or cfg["semi_synthetic_reps"]
    proc = p(cfg["paths"]["processed"])
    out = p("results") / STAGE
    out.mkdir(parents=True, exist_ok=True)
    arr = load_arrays(cfg)
    x_all, m_all = arr["steps"], arr["obs"]
    part = pd.read_csv(proc / "participants.tsv", sep="\t")
    ref = part[part.reference].reset_index(drop=True)
    ref["W"] = ref.wt_mec4 * ref.w_ref
    ref["activity_tertile"] = 0
    for c in [7, 8]:
        t = ref.cycle_pn == c
        ref.loc[t, "activity_tertile"] = pd.qcut(ref.loc[t, "true_steps"], 3, labels=False).values
    truth_des = Design(ref.W.values, ref.stratum.values, ref.psu.values)
    t_mean = truth_des.mean(ref.true_steps.values)[0]
    t_gap = truth_des.gap(ref.true_steps.values, ref.pir_group.values, ">=3.5", "<=1.3", ref.age_group.values)[0]
    truth = {"mean": t_mean, "gap_income": t_gap}
    don = part[part.incomplete]
    donors = {c: (m_all[don[don.cycle_pn == c].row.values], stratum_labels(don[don.cycle_pn == c])) for c in [7, 8]}
    key = f"steps_d{cfg['targets']['delta_steps']}_a{cfg['targets']['alpha']}"
    models, calibs, calg, hdon = {}, {}, {}, {}
    for dev in [7, 8]:
        models[dev] = Predictor(proc / "models" / f"dev{dev}", cfg)
        cb = pickle.load(open(proc / "models" / f"dev{dev}" / "calibrators.pkl", "rb"))
        calibs[dev], calg[dev] = cb[("WR", key)], cb[("GBM", key)]
        tr = part[part.reference & (part.cycle_pn == dev) & (part.split == "train")]
        hdon[dev] = (x_all[tr.row.values].reshape(-1, 1440), np.repeat(stratum_labels(tr), 7))
    rows = []
    for r in range(reps):
        smp = resample(rng, ref)
        x = x_all[smp.row.values]
        m = scenario_masks(rng, a.scenario, smp, x, donors)
        preds, Qs, scs, hds = [None] * len(smp), [], [], []
        parts_ = []
        for dev in [7, 8]:
            t = np.flatnonzero((smp.cycle_pn == 15 - dev).values)
            pr = models[dev].run(x[t], m[t], smp.iloc[t])
            Qc, med, sc, sel = apply(pr, "WR", "steps", cfg["targets"]["delta_steps"], calibs[dev])
            hd, _ = hot_deck(x[t], m[t], *hdon[dev], stratum_labels(smp.iloc[t]), rng, n_draws=5)
            qg, _, sg, _ = apply(pr, "GBM", "steps", cfg["targets"]["delta_steps"], calg[dev])
            parts_.append((t, pr, Qc, sc - calibs[dev]["tau"], hd, qg, sg - calg[dev]["tau"]))
        order = np.concatenate([t for t, *_ in parts_])
        pred = pd.concat([pr for _, pr, *_ in parts_], ignore_index=True)
        Qc = np.concatenate([p_[2] for p_ in parts_]); sc = np.concatenate([p_[3] for p_ in parts_])
        hd = np.concatenate([p_[4] for p_ in parts_])
        gbm = (np.concatenate([p_[5] for p_ in parts_]), np.concatenate([p_[6] for p_ in parts_]))
        df = smp.iloc[order].reset_index(drop=True)
        des = Design(df.W.values, df.stratum.values, df.psu.values)
        res = estimate_all(df, pred, Qc, sc, 0.0, hd, des, rng, n_mi=20, gbm=gbm, truth=df.true_steps.values)
        res["rep"] = r
        res["missing_fraction"] = float(1 - m.mean())
        rows.append(res)
        if r % 10 == 0:
            print(r, res[res.estimand == "gap_income"][["method", "est"]].round(0).values.tolist(), flush=True)
    long = pd.concat(rows, ignore_index=True)
    long["truth"] = long.estimand.map(truth)
    long["scenario"] = a.scenario
    long.to_csv(out / f"reps_{a.scenario}.tsv", sep="\t", index=False)
    summ = long.groupby(["method", "estimand"]).apply(lambda g: pd.Series({
        "truth": g.truth.iloc[0], "mean_est": g.est.mean(), "bias": (g.est - g.truth).mean(),
        "rmse": np.sqrt(((g.est - g.truth) ** 2).mean()),
        "coverage": ((g.lo <= g.truth) & (g.truth <= g.hi)).mean(), "mean_n_used": g.n_used.mean()})).reset_index()
    summ["scenario"] = a.scenario
    summ.to_csv(out / f"summary_{a.scenario}.tsv", sep="\t", index=False)
    write_json({"truth": truth, "reps": reps, "scenario": SCEN[a.scenario]}, out / f"truth_{a.scenario}.json")
    print(summ.to_string())
    write_provenance(f"{STAGE}/{a.scenario}", cfg, [proc / "participants.tsv"], [out / f"summary_{a.scenario}.tsv"])


if __name__ == "__main__":
    main()
