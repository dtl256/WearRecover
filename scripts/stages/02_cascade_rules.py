"""Participation cascade, exclusion under four inclusion rules by population subgroup (survey-weighted),
and wear-structure features for every adult with a device record."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.data import load_arrays, load_covariates  # noqa: E402
from lib.repro import load_config, p, set_global_seed, write_json, write_provenance  # noqa: E402
from lib.survey import Design  # noqa: E402
from lib.wearfeat import rule_pass, wear_features  # noqa: E402

STAGE = "02_cascade_rules"
SUBGROUPS = ["age_group", "female", "race", "pir_group", "education", "bmi_group", "health"]


def main():
    cfg = load_config()
    set_global_seed(cfg["seed"])
    out = p("results") / STAGE
    out.mkdir(parents=True, exist_ok=True)
    arr = load_arrays(cfg)
    cov = load_covariates(cfg)
    m = arr["obs"]
    device = arr["present"].any(1)
    adult = (cov.age >= cfg["adult_age"]).values
    examined = (cov.RIDSTATR == 2).values

    cascade = []
    for cyc in [7, 8]:
        c = (cov.cycle_pn == cyc).values
        cascade.append({"cycle": "2011-2012" if cyc == 7 else "2013-2014",
                        "examined_adults": int((c & adult & examined).sum()),
                        "device_record_adults": int((c & adult & device).sum()),
                        **{f"pass_{r}": int((c & adult & device & rule_pass(m, cfg['rules'][r])).sum())
                           for r in ["R1", "R2", "R3", "R4"]}})
    pd.DataFrame(cascade).to_csv(out / "cascade.tsv", sep="\t", index=False)

    sel = adult & device
    ms, cs = m[sel], cov[sel].reset_index(drop=True)
    feats = pd.DataFrame(wear_features(ms, arr["dow"][sel]))
    for r in ["R1", "R2", "R3"]:
        feats[f"pass_{r}"] = rule_pass(ms, cfg["rules"][r])
    feats.insert(0, "SEQN", cs.SEQN.values)
    feats.to_csv(p(cfg["paths"]["processed"]) / "adult_wear_features.tsv", sep="\t", index=False)

    des = Design(cs.wt_mec4, cs.stratum, cs.psu)
    rows = []
    for r in ["R1", "R2", "R3"]:
        exc = (~feats[f"pass_{r}"]).astype(float).values
        e, i = des.mean(exc)
        _, se, lo, hi = des.ci(e, i)
        rows.append({"rule": r, "variable": "All", "level": "All", "n": len(exc), "n_excluded": int(exc.sum()),
                     "pct_excluded": 100 * e, "lo": 100 * lo, "hi": 100 * hi})
        for v in SUBGROUPS:
            for lev in sorted(cs[v].astype(str).unique()):
                if lev == "missing":
                    continue
                dom = (cs[v].astype(str) == lev).values
                e, i = des.mean(exc, dom)
                _, se, lo, hi = des.ci(e, i)
                rows.append({"rule": r, "variable": v, "level": lev, "n": int(dom.sum()),
                             "n_excluded": int(exc[dom].sum()), "pct_excluded": 100 * e,
                             "lo": 100 * lo, "hi": 100 * hi})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "exclusion_by_subgroup.tsv", sep="\t", index=False)

    # income contrast in exclusion (low minus high PIR), with design-based CI
    contr = []
    for r in ["R1", "R2", "R3"]:
        exc = (~feats[f"pass_{r}"]).astype(float).values
        el, il = des.mean(exc, (cs.pir_group == "<=1.3").values)
        eh, ih = des.mean(exc, (cs.pir_group == ">=3.5").values)
        _, se, lo, hi = des.ci(el - eh, il - ih)
        contr.append({"rule": r, "low_minus_high_pp": 100 * (el - eh), "lo": 100 * lo, "hi": 100 * hi})
    contr = pd.DataFrame(contr)
    contr.to_csv(out / "exclusion_income_contrast.tsv", sep="\t", index=False)
    # unobserved share by clock hour and day of the week (days 2-8), by income group
    miss = ~ms.reshape(len(ms), 7, 24, 60)
    hr = []
    for g in ["All", "<=1.3", "1.3-3.5", ">=3.5"]:
        dom = np.ones(len(cs), bool) if g == "All" else (cs.pir_group == g).values
        w = cs.wt_mec4.values[dom]
        by_hour = (miss[dom].mean((1, 3)) * w[:, None]).sum(0) / w.sum()
        by_day = (miss[dom].mean((2, 3)) * w[:, None]).sum(0) / w.sum()
        hr += [{"pir_group": g, "axis": "hour", "index": h, "pct_unobserved": 100 * v} for h, v in enumerate(by_hour)]
        hr += [{"pir_group": g, "axis": "day", "index": d + 1, "pct_unobserved": 100 * v} for d, v in enumerate(by_day)]
    pd.DataFrame(hr).to_csv(out / "unobserved_by_hour_day.tsv", sep="\t", index=False)
    gate = {"G1_income_gap_ge3pp_any_rule": bool((contr.low_minus_high_pp.abs() >= 3).any()),
            "design_df": des.df, "mean_wear_min_per_day": float(feats.wear_min_per_day.mean()),
            "mean_missing_fraction": float(1 - feats.frac_observed.mean())}
    write_json(gate, out / "gate_G1.json")
    print(pd.DataFrame(cascade).to_string(), "\n", contr.to_string(), "\n", gate)
    write_provenance(STAGE, cfg, [p(cfg["paths"]["processed"]) / "arrays_2011_2014.npz"],
                     [out / "cascade.tsv", out / "exclusion_by_subgroup.tsv", out / "exclusion_income_contrast.tsv"],
                     extra=gate)


if __name__ == "__main__":
    main()
