"""H2: calibrate the reliability criterion on the development cycle, choose the best wear-time rule at the
same error tolerance on the same participants, and compare both once on the independent cycle.
Calibration participants are split in half: one half fits CQR and the isotonic map, the other half tests the
fixed threshold grid and every candidate wear-time rule with the same error bound. Each rule is also paired with
the WearRecover (or GBM) median, which separates the gain from the predictor and from the selection criterion."""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.conformal import best_rule, rule_table  # noqa: E402
from lib.evalrel import (OUT, apply, calibrate, crps_from_quantiles, named_rules, paired_retention_diff,  # noqa: E402
                         quantiles, risk_coverage, rule_candidates, summarise, threshold_rules)
from lib.repro import load_config, p, set_global_seed, write_json, write_provenance  # noqa: E402

STAGE = "09_reliability"
SUBGROUPS = ["age_group", "female", "race", "pir_group", "education"]


def choose_rule(rules, y, delta, w, groups, alpha, seed=None, min_part=50):
    """Best admissible rule among the given candidates on the given participants (used by stages 13 and 14)."""
    rows = rule_table(rules, y, delta, w, groups, 0.95, min_part)
    return best_rule(rows, alpha), pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, default=7)
    ap.add_argument("--mask", default="M5")
    a = ap.parse_args()
    cfg = load_config()
    set_global_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"] + 9)
    other = 15 - a.dev
    proc = p(cfg["paths"]["processed"])
    out = p("results") / STAGE / (f"dev{a.dev}" + ("" if a.mask == "M5" else f"_{a.mask}"))
    out.mkdir(parents=True, exist_ok=True)
    part = pd.read_csv(proc / "participants.tsv", sep="\t").set_index("row", drop=False)
    cal = pd.read_parquet(proc / "preds" / f"dev{a.dev}_c{a.dev}_cal_{a.mask}.parquet")
    test = pd.read_parquet(proc / "preds" / f"dev{a.dev}_c{other}_test_{a.mask}.parquet")
    w_cal = part.loc[cal.row, "w_ref"].values
    w_test = part.loc[test.row, "w_ref"].values
    deltas = {"steps": [cfg["targets"]["delta_steps"]] + cfg["targets"]["delta_steps_sens"],
              "cadence": [cfg["targets"]["delta_cadence"]]}
    alphas = [cfg["targets"]["alpha"]] + cfg["targets"]["alpha_sens"]
    summary, rulerows, paths, calibs = [], [], [], {}
    for outcome, dl in deltas.items():
        y_t = test[OUT[outcome][1]].values
        rules_t = threshold_rules(test, outcome)
        for delta in dl:
            for alpha in alphas:
                key = f"{outcome}_d{delta}_a{alpha}"
                entries, meds = {}, {}
                for model in ["WR", "GBM"]:
                    cb = calibrate(cal, model, outcome, delta, alpha, w_cal, cfg["seed"])
                    calibs[(model, key)] = cb
                    pth = pd.DataFrame(cb["path"]); pth["model"] = model; pth["setting"] = key
                    paths.append(pth)
                    Qc, med, sc, sel = apply(test, model, outcome, delta, cb)
                    entries[model] = (sel, med)
                    meds[model] = (apply(cal, model, outcome, delta, cb)[1], med)
                # one candidate table per setting: each rule with its own estimator, and with the WR / GBM median
                rr, best_all = rule_candidates(cal, outcome, delta, alpha, w_cal, cfg["seed"],
                                               estimates={m: v[0] for m, v in meds.items()})
                rr["setting"] = key
                rulerows.append(rr)
                best = best_all["all"]
                if best is not None:
                    entries[f"Best wear-time rule ({best})"] = rules_t[best]
                for f, lab in [("valid", "Best valid-day rule"), ("imputed", "Best imputation rule")]:
                    if best_all[f] is not None:
                        entries[f"{lab} ({best_all[f]})"] = rules_t[best_all[f]]
                for model in ["WR", "GBM"]:
                    b = best_all[model]
                    if b is not None:
                        entries[f"{model} + best wear-time rule ({b})"] = (rules_t[b][0], meds[model][1])
                for nm, v in named_rules(rules_t).items():
                    entries[nm] = v
                for name, (sel, est) in entries.items():
                    r = summarise(sel, est, y_t, delta, w_test, test.row.values)
                    r.update({"setting": key, "outcome": outcome, "delta": delta, "alpha": alpha, "method": name,
                              "tau": calibs[(name, key)]["tau"] if name in ("WR", "GBM") else None})
                    if name in ("WR", "GBM"):
                        cmp = [("best_rule", best), ("best_valid", best_all["valid"]),
                               ("best_imputed", best_all["imputed"]), ("same_model_rule", best_all[name])]
                        for tag, b in cmp:
                            if b is not None:
                                d, lo, hi = paired_retention_diff(sel.astype(float), rules_t[b][0].astype(float),
                                                                  w_test, test.row.values, rng)
                                r.update({f"minus_{tag}": d, f"minus_{tag}_lo": lo, f"minus_{tag}_hi": hi})
                    summary.append(r)
                print(key, best, [(s["method"][:20], round(s["retention"], 3), round(s["exceed"], 3))
                                  for s in summary if s["setting"] == key], flush=True)
    summary = pd.DataFrame(summary)
    summary.to_csv(out / "test_summary.tsv", sep="\t", index=False)
    pd.concat(rulerows).to_csv(out / "rule_family_calibration.tsv", sep="\t", index=False)
    write_json({k[0] + "|" + k[1]: {"tau": v["tau"], "n_fit": v["n_fit"], "n_test": v["n_test"]}
                for k, v in calibs.items()}, out / "calibration_split.json")
    pd.concat(paths).to_csv(out / "threshold_paths.tsv", sep="\t", index=False)
    if a.mask == "M5":
        pickle.dump(calibs, open(proc / "models" / f"dev{a.dev}" / "calibrators.pkl", "wb"))

    # point accuracy, interval calibration, risk-coverage and subgroup checks at the primary setting
    delta, alpha = cfg["targets"]["delta_steps"], cfg["targets"]["alpha"]
    acc, rc_all, aurc, subg, calbins = [], [], [], [], []
    for outcome in ["steps", "cadence"]:
        dlt = delta if outcome == "steps" else cfg["targets"]["delta_cadence"]
        key = f"{outcome}_d{dlt}_a{alpha}"
        y = test[OUT[outcome][1]].values
        k = OUT[outcome][0]
        for e in ["E0", "E1", "VD600", "VD1368", "E2", "E3", "E4"]:
            est = test[f"{e}_{k}"].values
            ok = ~np.isnan(est)
            acc.append({"outcome": outcome, "estimator": e, "available": ok.mean(),
                        "mae": np.average(np.abs(est - y)[ok], weights=w_test[ok]),
                        "within": np.average((np.abs(est - y) <= dlt)[ok], weights=w_test[ok])})
        for model in ["WR", "GBM"]:
            Q = quantiles(test, model, outcome)
            Qc, med, sc, sel = apply(test, model, outcome, dlt, calibs[(model, key)])
            acc.append({"outcome": outcome, "estimator": model, "available": 1.0,
                        "mae": np.average(np.abs(med - y), weights=w_test),
                        "within": np.average(np.abs(med - y) <= dlt, weights=w_test),
                        "crps": np.average(crps_from_quantiles(Qc, y), weights=w_test),
                        "cov90_raw": np.average((y >= Q[:, 0]) & (y <= Q[:, 6]), weights=w_test),
                        "cov90_cal": np.average((y >= Qc[:, 0]) & (y <= Qc[:, 6]), weights=w_test),
                        "width90_cal": np.average(Qc[:, 6] - Qc[:, 0], weights=w_test),
                        "cov50_cal": np.average((y >= Qc[:, 2]) & (y <= Qc[:, 4]), weights=w_test)})
            rc, au = risk_coverage(sc, med, y, dlt, w_test)
            rc["outcome"], rc["ranking"] = outcome, f"{model} reliability"
            rc_all.append(rc); aurc.append({"outcome": outcome, "ranking": f"{model} reliability", "aurc": au})
            sc = calibs[(model, key)]["iso"].predict(sc)  # calibrated probability of an error within delta
            bins = pd.qcut(sc, 10, duplicates="drop")
            ok = (np.abs(med - y) <= dlt).astype(float)
            cb = pd.DataFrame({"pred": sc, "obs": ok, "w": w_test, "bin": bins}).groupby("bin", observed=True).apply(
                lambda g: pd.Series({"pred": np.average(g.pred, weights=g.w), "obs": np.average(g.obs, weights=g.w),
                                     "n": len(g)}))
            cb["outcome"], cb["model"] = outcome, model
            calbins.append(cb.reset_index(drop=True))
            meta = part.loc[test.row]
            for v in SUBGROUPS:
                for lev in sorted(meta[v].astype(str).unique()):
                    if lev == "missing":
                        continue
                    dmask = (meta[v].astype(str) == lev).values
                    r = summarise(sel[dmask], med[dmask], y[dmask], dlt, w_test[dmask], test.row.values[dmask])
                    pm = Qc.mean(1)  # mean of the seven calibrated quantiles, a simple predictive-mean proxy
                    r.update({"signed_error_median": float(np.average((med - y)[dmask], weights=w_test[dmask])),
                              "signed_error_mean": float(np.average((pm - y)[dmask], weights=w_test[dmask])),
                              "mean_true": float(np.average(y[dmask], weights=w_test[dmask])),
                              "missing_fraction": float(np.average(test.frac_missing.values[dmask], weights=w_test[dmask]))})
                    r.update({"outcome": outcome, "model": model, "variable": v, "level": lev,
                              "n_participants": int(len(np.unique(test.row.values[dmask]))),
                              "cov90_cal": float(np.average(((y >= Qc[:, 0]) & (y <= Qc[:, 6]))[dmask],
                                                            weights=w_test[dmask]))})
                    subg.append(r)
        # wear-time ranking (total observed minutes) with the valid-day estimate and with imputation
        wear = test[[f"wear_day{d}" for d in range(1, 8)]].values.sum(1).astype(float)
        for e in ["VD600", "E2"]:
            est = test[f"{e}_{k}"].values
            rc, au = risk_coverage(wear + 1e-6 * np.random.default_rng(0).random(len(wear)), est, y, dlt, w_test)
            rc["outcome"], rc["ranking"] = outcome, f"Wear time ({e})"
            rc_all.append(rc); aurc.append({"outcome": outcome, "ranking": f"Wear time ({e})", "aurc": au})
    pd.DataFrame(acc).to_csv(out / "point_accuracy.tsv", sep="\t", index=False)
    pd.concat(rc_all).to_csv(out / "risk_coverage.tsv", sep="\t", index=False)
    pd.DataFrame(aurc).to_csv(out / "aurc.tsv", sep="\t", index=False)
    pd.DataFrame(subg).to_csv(out / "subgroup.tsv", sep="\t", index=False)
    pd.concat(calbins).to_csv(out / "calibration_bins.tsv", sep="\t", index=False)
    prim = summary[(summary.setting == f"steps_d{delta}_a{alpha}")]
    write_json(prim.to_dict("records"), out / "primary_endpoint.json")
    print(prim.to_string())
    print(pd.DataFrame(acc).to_string())
    print(pd.DataFrame(aurc).to_string())
    write_provenance(f"{STAGE}/" + out.name, cfg, [proc / "preds"], [out / "test_summary.tsv"])


if __name__ == "__main__":
    main()
