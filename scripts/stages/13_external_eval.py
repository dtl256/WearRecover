"""External evaluation on NHANES 2005-2006 hip-worn devices (different placement, device, step algorithm
and a waking-hours protocol). The 2011-2012 model is applied unchanged; the reliability criterion is
evaluated (a) with the 2011-2012 calibration carried over and (b) after recalibration on half of the
external reference participants, with the other half used for evaluation."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.evalrel import OUT, apply, calibrate, named_rules, paired_retention_diff, summarise, threshold_rules  # noqa: E402
from lib.masks import make_masks  # noqa: E402
from lib.predictor import Predictor  # noqa: E402
from lib.repro import load_config, p, set_global_seed, write_json, write_provenance  # noqa: E402
from lib.runest import stratum_labels  # noqa: E402

STAGE = "13_external_eval"
MIN_WEAR = 720  # reference: >= 12 h of waking wear on all seven days
K = 5
SWEEP = [500, 1000, 1500, 2000, 3000]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-wear", type=int, default=MIN_WEAR, help="reference: minutes of wear required on all 7 days")
    a = ap.parse_args()
    cfg = load_config()
    set_global_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"] + 13)
    proc = p(cfg["paths"]["processed"])
    tag = "" if a.min_wear == MIN_WEAR else f"_ref{a.min_wear}"
    out = p("results") / STAGE / tag.lstrip("_") if tag else p("results") / STAGE
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(proc / "external_2005_2006.npz")
    x, m = z["steps"], z["obs"]
    cov = pd.read_csv(proc / "external_2005_2006_cov.tsv", sep="\t")
    cov["age"], cov["female"] = cov.RIDAGEYR, (cov.RIAGENDR == 2).astype(int)
    cov["age_group"] = pd.cut(cov.age, [19, 39, 59, 200], labels=["20-39", "40-59", "60+"]).astype(str)
    per_day = m.sum(2)
    adult = (cov.age >= cfg["adult_age"]).values & (per_day.sum(1) > 0)
    ref = adult & (per_day >= a.min_wear).all(1)
    don = adult & ~ref
    ri = np.flatnonzero(ref)
    half = rng.permutation(len(ri))
    split = np.where(np.isin(np.arange(len(ri)), half[: len(ri) // 2]), "cal", "test")
    rows = np.repeat(ri, K)
    sp = np.repeat(split, K)
    st = stratum_labels(cov.iloc[rows])
    dm = make_masks(rng, "M5", n=len(rows), donor_masks=m[don], donor_strata=stratum_labels(cov[don]),
                    target_strata=st)
    mm = m[rows] & dm
    pr = Predictor(proc / "models" / "dev7", cfg).run(x[rows], mm, cov.iloc[rows])
    pr.insert(0, "row", rows)
    pr["split"] = sp
    pr["true_steps"] = x[rows].sum((1, 2)) / 7
    pr["true_cadence"] = np.partition(x[rows], -30, 2)[:, :, -30:].mean(2).mean(1)
    pr.to_parquet(proc / "preds" / f"external_2005_2006{tag}.parquet")
    cal, test = pr[pr.split == "cal"].reset_index(drop=True), pr[pr.split == "test"].reset_index(drop=True)
    w_c, w_t = np.ones(len(cal)), np.ones(len(test))
    delta, alpha = cfg["targets"]["delta_steps"], cfg["targets"]["alpha"]
    key = f"steps_d{delta}_a{alpha}"
    carried = pickle.load(open(proc / "models" / "dev7" / "calibrators.pkl", "rb"))
    y = test.true_steps.values
    rows_out = []
    for model in ["WR", "GBM"]:
        _, med, sc, sel = apply(test, model, "steps", delta, carried[(model, key)])
        r = summarise(sel, med, y, delta, w_t, test.row.values)
        r.update({"method": f"{model}, calibration carried over from 2011-2012", "mae": float(np.abs(med - y).mean())})
        rows_out.append(r)
        cb = calibrate(cal, model, "steps", delta, alpha, w_c, cfg["seed"])
        _, med, sc, sel_l = apply(test, model, "steps", delta, cb)
        r = summarise(sel_l, med, y, delta, w_t, test.row.values)
        r.update({"method": f"{model}, recalibrated on external half", "mae": float(np.abs(med - y).mean())})
        rows_out.append(r)
        if model == "WR":
            sel_wr = sel_l
    rules_t = threshold_rules(test, "steps")
    from lib.evalrel import rule_candidates
    rr, bb = rule_candidates(cal, "steps", delta, alpha, w_c, cfg["seed"])
    best = bb["all"]
    rr.to_csv(out / "rule_family_external_cal.tsv", sep="\t", index=False)
    ent = dict(named_rules(rules_t))
    if best is not None:
        ent[f"Best wear-time rule ({best})"] = rules_t[best]
    for name, (sel, est) in ent.items():
        r = summarise(sel, est, y, delta, w_t, test.row.values)
        r.update({"method": name, "mae": float(np.nanmean(np.abs(est - y)))})
        if name.startswith("Best"):
            d, lo, hi = paired_retention_diff(sel_wr.astype(float), sel.astype(float), w_t, test.row.values, rng)
            r.update({"wr_minus_rule": d, "diff_lo": lo, "diff_hi": hi})
        rows_out.append(r)
    for e in ["E0", "E1", "E2", "E4", "VD600"]:
        est = test[f"{e}_s"].values
        rows_out.append({"method": f"point:{e}", "mae": float(np.nanmean(np.abs(est - y)))})
    # boundary of applicability: tolerance needed before anyone can be certified after local recalibration
    sweep = []
    for d in SWEEP:
        b = rule_candidates(cal, "steps", d, alpha, w_c, cfg["seed"])[1]["all"]
        for model in ["WR", "GBM"]:
            for how, cb in [("carried over", carried.get((model, f"steps_d{d}_a{alpha}"))),
                            ("recalibrated", calibrate(cal, model, "steps", d, alpha, w_c, cfg["seed"]))]:
                if cb is None:  # carried-over calibrators exist only for the tolerances fitted in development
                    continue
                _, med, _, sl = apply(test, model, "steps", d, cb)
                r = summarise(sl, med, y, d, w_t, test.row.values)
                r.update({"delta": d, "method": model, "calibration": how, "admissible": cb["tau"] is not None})
                sweep.append(r)
        if b is not None:
            r = summarise(rules_t[b][0], rules_t[b][1], y, d, w_t, test.row.values)
            r.update({"delta": d, "method": f"Best wear-time rule ({b})", "calibration": "recalibrated",
                      "admissible": True})
            sweep.append(r)
    pd.DataFrame(sweep).to_csv(out / "external_delta_sweep.tsv", sep="\t", index=False)
    for e in ["WR_s_q50", "GBM_s_q50", "E2_s", "E4_s", "VD600_s"]:
        rows_out.append({"method": f"bias:{e.split('_')[0]}", "mae": float(np.nanmean(test[e].values - y))})
    res = pd.DataFrame(rows_out)
    res.to_csv(out / "external_results.tsv", sep="\t", index=False)
    summ = {"n_reference": int(ref.sum()), "n_cal": int((split == "cal").sum()), "n_test": int((split == "test").sum()),
            "n_donors": int(don.sum()), "mean_true_steps": float(pr.true_steps.mean()),
            "mean_missing_fraction_masked": float(1 - mm.mean()), "best_rule": best}
    write_json(summ, out / "external_summary.json")
    print(summ)
    print(res.to_string())
    write_provenance(STAGE + ("/" + tag.lstrip("_") if tag else ""), cfg, [proc / "external_2005_2006.npz"], [out / "external_results.tsv"], extra=summ)


if __name__ == "__main__":
    main()
