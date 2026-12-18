"""Assemble the result tables and the combined estimator x mask table used by Figure 3."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.repro import load_config, p, set_global_seed, write_provenance  # noqa: E402
from lib.survey import Design  # noqa: E402

STAGE = "15_tables"
EST_LAB = {"E0": "Observed steps only", "E1": "Scaled by wear time", "VD600": "Valid-day mean (10 h)",
           "VD1368": "Valid-day mean (22.8 h)", "E2": "Same-time-of-day mean", "E3": "Same-time-of-day median",
           "E4": "Shrinkage to population profile", "E5": "Nearest-neighbour hot-deck",
           "GBM": "Gradient-boosted quantiles", "WR": "WearRecover"}
MASK_LAB = {"h1_M5": "Real wear patterns", "h1_M7": "Consumer-grade wear", "h1_M1_20": "Random minutes, 20%",
            "h1_M2_20": "Gaps of 1-12 h, 20%", "h1_M3_20": "Same clock window daily, 20%",
            "h1_M4_20": "Whole days, 20%", "h1_M6_20": "Off when active, 20%"}


def learned_rows(proc, cfg):
    recs = []
    for f in sorted((proc / "preds").glob("dev7_h1_*.parquet")):
        d = pd.read_parquet(f)
        name = f.stem.replace("dev7_", "")
        for mdl in ["WR", "GBM"]:
            es, ec = d[f"{mdl}_s_q50"], d[f"{mdl}_c_q50"]
            recs.append({"set": name, "estimator": mdl, "n": len(d), "available": 1.0,
                         "mae_steps": (es - d.true_steps).abs().mean(), "bias_steps": (es - d.true_steps).mean(),
                         "within500": ((es - d.true_steps).abs() <= cfg["targets"]["delta_steps"]).mean(),
                         "mae_cadence": (ec - d.true_cadence).abs().mean(),
                         "within5_cadence": ((ec - d.true_cadence).abs() <= cfg["targets"]["delta_cadence"]).mean(),
                         "frac_missing": d.frac_missing.mean()})
    return pd.DataFrame(recs)


def table1(proc, res):
    part = pd.read_csv(proc / "participants.tsv", sep="\t")
    dev = part[part.device_adult].reset_index(drop=True)
    des = Design(dev.wt_mec4, dev.stratum, dev.psu)
    groups = {"All adults with a device record": np.ones(len(dev), bool),
              "Complete-wear reference participants": dev.reference.values}
    rows = []
    for v, levels in [("age_group", ["20-39", "40-59", "60+"]), ("female", [0, 1]),
                      ("race", ["Mexican American", "Other Hispanic", "NH White", "NH Black", "NH Asian", "Other/multiracial"]),
                      ("pir_group", ["<=1.3", "1.3-3.5", ">=3.5", "missing"]),
                      ("education", ["<HS", "HS", "Some college", "College+", "missing"]),
                      ("bmi_group", ["<25", "25-30", ">=30", "missing"]),
                      ("health", ["Excellent/very good", "Good", "Fair/poor", "missing"])]:
        for lev in levels:
            r = {"variable": v, "level": str(lev)}
            for g, dom in groups.items():
                ind = (dev[v] == lev).values.astype(float)
                e, _ = des.mean(ind, dom)
                r[f"{g}: n"] = int((ind * dom).sum())
                r[f"{g}: weighted %"] = 100 * e
            rows.append(r)
    rows.insert(0, {"variable": "All", "level": "All",
                    **{f"{g}: n": int(dom.sum()) for g, dom in groups.items()},
                    **{f"{g}: weighted %": 100 * des.mean(dom.astype(float))[0] for g, dom in groups.items()}})
    t = pd.DataFrame(rows)
    exc = pd.read_csv(res / "02_cascade_rules/exclusion_by_subgroup.tsv", sep="\t")
    exc["level"] = exc.level.astype(str)
    for rl in ["R1", "R2", "R3"]:
        e = exc[exc.rule == rl].set_index(["variable", "level"])
        t[f"Excluded by {rl}, weighted %"] = [e.pct_excluded.get((a, b), np.nan) for a, b in zip(t.variable, t.level)]
    return t


def main():
    cfg = load_config()
    set_global_seed(cfg["seed"])
    proc = p(cfg["paths"]["processed"])
    res = p("results")
    out = res / STAGE
    out.mkdir(parents=True, exist_ok=True)
    mf = pd.read_csv(res / "06_h1_summary/estimator_by_mask.tsv", sep="\t")
    allm = pd.concat([mf, learned_rows(proc, cfg)], ignore_index=True)
    allm["estimator_label"] = allm.estimator.map(EST_LAB)
    allm.to_csv(out / "estimator_by_mask_all.tsv", sep="\t", index=False)
    t2 = allm[allm.set.isin(MASK_LAB)].copy()
    t2["mask"] = t2.set.map(MASK_LAB)
    t2 = t2[["mask", "estimator_label", "available", "mae_steps", "bias_steps", "within500", "mae_cadence",
             "within5_cadence"]]
    t2.to_csv(out / "table2_estimators.tsv", sep="\t", index=False)
    table1(proc, res).to_csv(out / "table1_characteristics.tsv", sep="\t", index=False)
    ts = pd.read_csv(res / "09_reliability/dev7/test_summary.tsv", sep="\t")
    ts.to_csv(out / "table3_reliability_all_settings.tsv", sep="\t", index=False)
    f = res / "10_real_population/national_estimates.tsv"
    if f.exists():
        pd.read_csv(f, sep="\t").to_csv(out / "table4_national.tsv", sep="\t", index=False)
    write_provenance(STAGE, cfg, [res / "06_h1_summary/estimator_by_mask.tsv"], [out / "table2_estimators.tsv"])


if __name__ == "__main__":
    main()
