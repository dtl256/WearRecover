"""National estimates from the real NHANES 2011-2014 device data under seven approaches (P1-P7).
Each participant's learned prediction comes from the model developed on the other cycle (cross-fitting).
Also: activity-dependent missingness sensitivity, scaling the imputed missing contribution by k."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.data import load_arrays  # noqa: E402
from lib.estimators import hot_deck  # noqa: E402
from lib.evalrel import apply  # noqa: E402
from lib.popmethods import IPW_COVS, _estimands, estimate_all, ipw, mi_draws  # noqa: E402
from lib.repro import load_config, p, set_global_seed, write_json, write_provenance  # noqa: E402
from lib.runest import stratum_labels  # noqa: E402
from lib.survey import Design, rubin  # noqa: E402

STAGE = "10_real_population"


def describe_availability(exam, has, out):
    """Weighted distribution of each covariate among examined adults with and without a device record."""
    rows = []
    for v in IPW_COVS:
        for lev in sorted(exam[v].astype(str).unique()):
            x = (exam[v].astype(str) == lev).values.astype(float)
            r = {"variable": v, "level": lev}
            for lab, g in [("device", has), ("no_device", ~has)]:
                r[f"pct_{lab}"] = 100 * np.average(x[g], weights=exam.wt_mec4.values[g])
                r[f"n_{lab}"] = int(x[g].sum())
            rows.append(r)
    pd.DataFrame(rows).to_csv(out / "device_availability.tsv", sep="\t", index=False)


def weight_diagnostics(part, out):
    """Balance of the complete-week reference participants against all device adults, before and after the
    inverse-propensity weight, with the effective sample size of the weights."""
    dev = part[part.device_adult].copy()
    ref = dev.reference.values
    rows = []
    for v in IPW_COVS:
        for lev in sorted(dev[v].astype(str).unique()):
            x = (dev[v].astype(str) == lev).values.astype(float)
            pa = np.average(x, weights=dev.wt_mec4.values)
            pb = np.average(x[ref], weights=dev.wt_mec4.values[ref])
            pc = np.average(x[ref], weights=(dev.wt_mec4 * dev.w_ref).values[ref])
            sd = np.sqrt(max(pa * (1 - pa), 1e-9))
            rows.append({"variable": v, "level": lev, "pct_all_device": 100 * pa, "pct_reference_unweighted": 100 * pb,
                         "pct_reference_weighted": 100 * pc, "smd_before": (pb - pa) / sd, "smd_after": (pc - pa) / sd})
    w = dev.w_ref.values[ref]
    W = (dev.wt_mec4 * dev.w_ref).values[ref]
    d = pd.DataFrame(rows)
    d.to_csv(out / "weight_balance.tsv", sep="\t", index=False)
    write_json({"n_reference": int(ref.sum()), "ess_propensity_weight": float(w.sum() ** 2 / (w ** 2).sum()),
                "ess_combined_weight": float(W.sum() ** 2 / (W ** 2).sum()),
                "max_over_median_propensity_weight": float(w.max() / np.median(w)),
                "max_abs_smd_before": float(d.smd_before.abs().max()), "max_abs_smd_after": float(d.smd_after.abs().max())},
               out / "weight_summary.json")


def main():
    cfg = load_config()
    set_global_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"] + 10)
    proc = p(cfg["paths"]["processed"])
    out = p("results") / STAGE
    out.mkdir(parents=True, exist_ok=True)
    arr = load_arrays(cfg)
    x_all, m_all = arr["steps"], arr["obs"]
    part = pd.read_csv(proc / "participants.tsv", sep="\t").set_index("row", drop=False)
    key = f"steps_d{cfg['targets']['delta_steps']}_a{cfg['targets']['alpha']}"
    preds, Qs, scores, taus, hds, Qg, sg = [], [], [], [], [], [], []
    for dev in [7, 8]:
        other = 15 - dev
        pr = pd.read_parquet(proc / "preds" / f"dev{dev}_real_c{other}.parquet")
        calib = pickle.load(open(proc / "models" / f"dev{dev}" / "calibrators.pkl", "rb"))[("WR", key)]
        if calib["tau"] is None:
            raise SystemExit(f"no admissible threshold for {key} in development cycle {dev}")
        Qc, med, sc, sel = apply(pr, "WR", "steps", cfg["targets"]["delta_steps"], calib)
        cg = pickle.load(open(proc / "models" / f"dev{dev}" / "calibrators.pkl", "rb"))[("GBM", key)]
        q_g, _, s_g, _ = apply(pr, "GBM", "steps", cfg["targets"]["delta_steps"], cg)
        Qg.append(q_g); sg.append(s_g - cg["tau"])
        tr = part[part.reference & (part.cycle_pn == dev) & (part.split == "train")]
        rows = pr.row.values
        s, _ = hot_deck(x_all[rows], m_all[rows], x_all[tr.row.values].reshape(-1, 1440),
                        np.repeat(stratum_labels(tr), 7), stratum_labels(part.loc[rows]), rng, n_draws=10)
        preds.append(pr); Qs.append(Qc); scores.append(sc); taus.append(np.full(len(pr), calib["tau"])); hds.append(s)
    pred = pd.concat(preds, ignore_index=True)
    Qc, score, tau, hd = np.concatenate(Qs), np.concatenate(scores), np.concatenate(taus), np.concatenate(hds)
    df = part.loc[pred.row.values].reset_index(drop=True)
    des = Design(df.wt_mec4.values, df.stratum.values, df.psu.values)
    # who has a device record among examined adults: description and an availability weight for P6a
    exam = part[(part.age >= cfg["adult_age"]) & (part.wt_mec2 > 0)].copy()
    has = exam.row.isin(pred.row).values
    exam["avail_w"] = ipw(exam, has)
    avail_w = exam.set_index("row").loc[pred.row.values, "avail_w"].values
    describe_availability(exam, has, out)
    weight_diagnostics(part, out)
    # P7 uses each cycle's own calibrated threshold: express the score relative to tau
    res = estimate_all(df, pred, Qc, score - tau, 0.0, hd, des, rng, n_mi=20,
                       gaps=("income", "education", "race"),
                       gbm=(np.concatenate(Qg), np.concatenate(sg)), avail_w=avail_w)
    res.to_csv(out / "national_estimates.tsv", sep="\t", index=False)
    print(res.to_string())

    # who is analysed under each approach (weighted share of device adults)
    wear = pred[[f"wear_day{d}" for d in range(1, 8)]].values
    share = {"P1": (wear >= 1368).sum(1) >= 3, "P2": (wear >= 600).sum(1) >= 4, "P4": pred.ukb_pass.values,
             "P6": wear.sum(1) > 0, "P7": (score >= tau) & (wear.sum(1) > 0)}
    srows = []
    for k, v in share.items():
        for g in ["All", "<=1.3", "1.3-3.5", ">=3.5"]:
            dom = np.ones(len(df), bool) if g == "All" else (df.pir_group == g).values
            srows.append({"approach": k, "pir_group": g,
                          "pct_analysed": 100 * np.average(v[dom].astype(float), weights=df.wt_mec4.values[dom])})
    pd.DataFrame(srows).to_csv(out / "analysed_share.tsv", sep="\t", index=False)

    # sensitivity: missing contribution scaled by k (all, or only in the low-income group)
    anyd = wear.sum(1) > 0
    draws = mi_draws(Qc, pred.E0_s.values, pred.frac_missing.values <= 0, rng, 20)
    contrib = draws - pred.E0_s.values[:, None]
    srows = []
    for scope in ["all", "low_income_only"]:
        for k in cfg["mnar_k"]:
            kk = np.where((df.pir_group == "<=1.3").values[:, None] | (scope == "all"), k, 1.0)
            d = pred.E0_s.values[:, None] + kk * contrib
            per = {}
            for j in range(d.shape[1]):
                for name, (e, v) in _estimands(des, np.where(anyd, d[:, j], np.nan), df, anyd).items():
                    per.setdefault(name, ([], []))
                    per[name][0].append(e); per[name][1].append(v)
            for name, (es, vs) in per.items():
                q, se, lo, hi = rubin(es, vs, des.df)
                srows.append({"scope": scope, "k": k, "estimand": name, "est": q, "lo": lo, "hi": hi})
    sens = pd.DataFrame(srows)
    sens.to_csv(out / "mnar_sensitivity.tsv", sep="\t", index=False)
    print(sens.to_string())
    write_json({"n_device_adults": int(len(df)), "n_examined_adults": int(len(exam)), "design_df": des.df,
                "n_complete_weeks": int((pred.frac_missing <= 0).sum()),
                "n_pir_missing": int((df.pir_group == "missing").sum()),
                "n_by_pir": df.pir_group.value_counts().to_dict(),
                "mean_missing_fraction": float(pred.frac_missing.mean())}, out / "summary.json")
    write_provenance(STAGE, cfg, [proc / "preds"], [out / "national_estimates.tsv", out / "mnar_sensitivity.tsv"])


if __name__ == "__main__":
    main()
