"""Sensitivity of the primary comparison to the step-counting algorithm and the wear definition.
For the revised step algorithm the 2011-2012 model retrained on those steps (07_train --steps vsrev) is used;
the wear-definition variants apply the main 2011-2012 model unchanged. Under each definition, calibration and
the wear-time rule are re-chosen on the 2011-2012 calibration participants (unweighted), then evaluated on
2013-2014. Reference participants new to a variant (never used to develop the model) all join the calibration set.
Calibration and rule choice use the same participant split and error bound as the main analysis (stage 09)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.data import load_arrays, peak30  # noqa: E402
from lib.evalrel import apply, calibrate, named_rules, paired_retention_diff, rule_candidates, summarise, threshold_rules  # noqa: E402
from lib.masks import make_masks  # noqa: E402
from lib.predictor import Predictor  # noqa: E402
from lib.repro import load_config, p, set_global_seed, write_provenance  # noqa: E402
from lib.runest import stratum_labels  # noqa: E402

STAGE = "14_sensitivity"
VARIANTS = {"Main analysis": {}, "Verisense revised step algorithm": {"steps_source": "vsrev"},
            "Troiano wear algorithm": {"wear_source": "troiano"},
            "Unknown wear counted as non-wear": {"unknown_as_wear": False}}


def build(cfg, arr, part, rng, keep_reference=False):
    """Reference weeks under the variant definition. When the variant leaves no complete weeks
    (unknown-coded minutes counted as non-wear), the main reference participants are kept and their
    unknown-coded minutes are removed from the observed data in addition to the donor pattern."""
    m, x = arr["obs"], arr["steps"]
    pool = part.device_adult.values
    complete = (m.sum(2) == 1440).all(1) & arr["present"].all(1)
    if keep_reference:
        complete = part.reference.values
    ref = pool & complete
    inc = pool & ~complete
    split = part.split.values.copy()
    new = ref & ~part.reference.values
    split[new] = "cal"  # never seen in model development, so every such participant can calibrate
    sets = {}
    for c, sp, k in [(7, "cal", 10), (8, None, 5)]:
        t = ref & (part.cycle_pn.values == c) & ((split == sp) if sp else True)
        d = inc & (part.cycle_pn.values == c)
        rows = np.repeat(np.flatnonzero(t), k)
        mk = make_masks(rng, "M5", n=len(rows), donor_masks=m[d], donor_strata=stratum_labels(part[d]),
                        target_strata=stratum_labels(part.iloc[rows]))
        if keep_reference:
            mk = mk & m[rows]
        sets[c] = (rows, mk)
    return sets


def main():
    cfg = load_config()
    set_global_seed(cfg["seed"])
    proc = p(cfg["paths"]["processed"])
    out = p("results") / STAGE
    out.mkdir(parents=True, exist_ok=True)
    part = pd.read_csv(proc / "participants.tsv", sep="\t")
    pr_main = Predictor(proc / "models" / "dev7", cfg)
    # a different step algorithm changes the outcome itself, so its model is trained on that algorithm's steps;
    # the wear-definition variants reuse the main model and are recalibrated
    pr_vs = Predictor(proc / "models" / "dev7_vsrev", cfg)
    delta, alpha = cfg["targets"]["delta_steps"], cfg["targets"]["alpha"]
    rows_out = []
    for vname, kw in VARIANTS.items():
        rng = np.random.default_rng(cfg["seed"] + 14)
        arr = load_arrays(cfg, **kw)
        x = arr["steps"]
        sets = build(cfg, arr, part, rng, keep_reference=kw.get("unknown_as_wear") is False)
        pr = pr_vs if kw.get("steps_source") == "vsrev" else pr_main
        preds = {}
        for c, (rows, mk) in sets.items():
            d = pr.run(x[rows], mk, part.iloc[rows])
            d.insert(0, "row", rows)
            d["true_steps"] = x[rows].sum((1, 2)) / 7
            d["true_cadence"] = peak30(x[rows])
            preds[c] = d
        cal, test = preds[7], preds[8]
        w_c, w_t = np.ones(len(cal)), np.ones(len(test))
        y = test.true_steps.values
        best = rule_candidates(cal, "steps", delta, alpha, w_c, cfg["seed"])[1]["all"]
        rules_t = threshold_rules(test, "steps")
        cb = calibrate(cal, "WR", "steps", delta, alpha, w_c, cfg["seed"])
        _, med, sc, sel = apply(test, "WR", "steps", delta, cb)
        r = summarise(sel, med, y, delta, w_t, test.row.values)
        r.update({"variant": vname, "method": "WearRecover", "n_reference_test": int(len(np.unique(test.row))),
                  "n_calibration": int(len(np.unique(cal.row))),
                  "mean_true_steps": float(test.drop_duplicates("row").true_steps.mean())})
        if best is not None:
            dd, lo, hi = paired_retention_diff(sel.astype(float), rules_t[best][0].astype(float), w_t,
                                               test.row.values, rng)
            r.update({"retention_minus_best_rule": dd, "diff_lo": lo, "diff_hi": hi})
        rows_out.append(r)
        ent = dict(named_rules(rules_t))
        if best is not None:
            ent[f"Best wear-time rule ({best})"] = rules_t[best]
        for name, (s, est) in ent.items():
            r = summarise(s, est, y, delta, w_t, test.row.values)
            r.update({"variant": vname, "method": name})
            rows_out.append(r)
        print(vname, best, [(q["method"][:24], round(q["retention"], 3), round(q["exceed"], 3))
                            for q in rows_out if q["variant"] == vname], flush=True)
    res = pd.DataFrame(rows_out)
    res.to_csv(out / "sensitivity_variants.tsv", sep="\t", index=False)
    write_provenance(STAGE, cfg, [proc / "models" / "dev7"], [out / "sensitivity_variants.tsv"])


if __name__ == "__main__":
    main()
