"""WearRecover against general-purpose deep imputation (SAITS, CSDI) on the same 2013-2014 test weeks:
point accuracy, and, for the models with a predictive distribution, retention at the same error target with the
same calibration on the 2011-2012 calibration participants."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.evalrel import apply, calibrate, paired_retention_diff, rule_candidates, summarise, threshold_rules  # noqa: E402
from lib.repro import load_config, p, set_global_seed, write_provenance  # noqa: E402

STAGE = "17_deep_compare"


def merged(proc, name, cfg):
    """Main predictions use each model's configured target scale; the other scale (log steps, the usual choice
    for skewed counts) is merged with a _LOG/_LIN column suffix as a sensitivity analysis."""
    base = pd.read_parquet(proc / "preds" / f"dev7_{name}.parquet")
    for mdl in ["saits", "csdi"]:
        main = cfg["deep"][mdl].get("target", "linear")
        for tgt in ["linear", "log"]:
            f = proc / "preds" / f"dev7_{name}_{mdl}_{tgt}.parquet"
            if not f.exists():
                continue
            d = pd.read_parquet(f).drop(columns="true_steps")
            if tgt != main:
                sfx = "_LOG" if tgt == "log" else "_LIN"
                d = d.rename(columns=lambda c: c.replace(mdl.upper(), mdl.upper() + sfx) if c not in ("row", "rep") else c)
            base = base.merge(d, on=["row", "rep"], how="left")
    return base


def accuracy(df, w, delta, methods, subset):
    y = df.true_steps.values
    rows = []
    for lab, col in methods.items():
        est = df[col].values
        ok = ~np.isnan(est)
        rows.append({"subset": subset, "method": lab, "available": float(ok.mean()),
                     "mae": float(np.average(np.abs(est - y)[ok], weights=w[ok])),
                     "within": float(np.average((np.abs(est - y) <= delta)[ok], weights=w[ok]))})
    return rows


def main():
    cfg = load_config()
    set_global_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"] + 17)
    proc = p(cfg["paths"]["processed"])
    out = p("results") / STAGE
    out.mkdir(parents=True, exist_ok=True)
    part = pd.read_csv(proc / "participants.tsv", sep="\t").set_index("row", drop=False)
    cal, test = merged(proc, "c7_cal_M5", cfg), merged(proc, "c8_test_M5", cfg)
    delta, alpha = cfg["targets"]["delta_steps"], cfg["targets"]["alpha"]
    pt = {"WearRecover": "WR_s_q50", "Gradient-boosted quantiles": "GBM_s_q50", "SAITS": "SAITS_s", "SAITS (log-scale target)": "SAITS_LOG_s",
          "Same-time-of-day imputation": "E2_s", "10-h valid-day mean": "VD600_s"}
    w_t = part.loc[test.row, "w_ref"].values
    acc = accuracy(test, w_t, delta, pt, "all test weeks")
    sub = test[test.CSDI_s_q50.notna()].reset_index(drop=True)
    w_s = part.loc[sub.row, "w_ref"].values
    acc += accuracy(sub, w_s, delta, {**pt, "CSDI (median)": "CSDI_s_q50", "CSDI (mean)": "CSDI_s",
                     "CSDI (log-scale target, median)": "CSDI_LOG_s_q50", "CSDI (log-scale target, mean)": "CSDI_LOG_s"},
                    "one week per participant")
    pd.DataFrame(acc).to_csv(out / "accuracy.tsv", sep="\t", index=False)

    w_c = part.loc[cal.row, "w_ref"].values
    y_c, y_s = cal.true_steps.values, sub.true_steps.values
    sel, rows = {}, []
    for mdl, lab in [("WR", "WearRecover"), ("GBM", "Gradient-boosted quantiles"), ("CSDI", "CSDI"),
                     ("CSDI_LOG", "CSDI (log-scale target)")]:
        cb = calibrate(cal, mdl, "steps", delta, alpha, w_c, cfg["seed"])
        _, med, _, s = apply(sub, mdl, "steps", delta, cb)
        sel[lab] = (s, med)
    rules_s = threshold_rules(sub, "steps")
    b = rule_candidates(cal, "steps", delta, alpha, w_c, cfg["seed"])[1]["all"]
    sel[f"Best wear-time rule ({b})"] = rules_s[b]
    for lab, (s, est) in sel.items():
        r = summarise(s, est, y_s, delta, w_s, sub.row.values)
        r["method"] = lab
        for ref in ["CSDI", f"Best wear-time rule ({b})"]:
            if lab != ref:
                d, lo, hi = paired_retention_diff(s.astype(float), sel[ref][0].astype(float), w_s, sub.row.values, rng)
                tag = "csdi" if ref == "CSDI" else "best_rule"
                r.update({f"minus_{tag}": d, f"minus_{tag}_lo": lo, f"minus_{tag}_hi": hi})
        rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(out / "selection.tsv", sep="\t", index=False)
    print(pd.DataFrame(acc).to_string())
    print(res.to_string())
    write_provenance(STAGE, cfg, [proc / "preds"], [out / "accuracy.tsv", out / "selection.tsv"])


if __name__ == "__main__":
    main()
