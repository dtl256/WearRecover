"""H1 (same observed fraction, different missingness structure -> different error) and the model-free
estimator x mask table, evaluated on the independent 2013-2014 reference cohort. Population curves,
the shrinkage constant and hot-deck donor days come from the 2011-2012 training split only."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.data import load_arrays  # noqa: E402
from lib.masks import make_masks  # noqa: E402
from lib.repro import load_config, p, set_global_seed, write_json, write_provenance  # noqa: E402
from lib.runest import population_curves, run_model_free, stratum_labels  # noqa: E402
from lib.wearfeat import wear_features  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
STAGE = "05_structure_baselines"


def load_set(path):
    z = np.load(path)
    m = np.unpackbits(z["bits"], axis=1)[:, :7 * 1440].astype(bool).reshape(-1, 7, 1440)
    return z["rows"], z["rep"], m


def tune_k(x, strata, curves, rng):
    ks = [5, 15, 30, 60, 120, 240, 480]
    ms = [make_masks(rng, "M2", n=len(x), f=0.2), make_masks(rng, "M4", n=len(x), f=0.2),
          make_masks(rng, "M3", n=len(x), f=0.2)]
    y = x.sum((1, 2)) / 7
    res = {}
    from lib.estimators import impute_eb
    from lib.runest import curves_for
    pc = curves_for(strata, curves)
    for k in ks:
        res[k] = float(np.mean([np.abs(impute_eb(x, m, pc, k).sum((1, 2)) / 7 - y).mean() for m in ms]))
    return min(res, key=res.get), res


def main():
    cfg = load_config()
    set_global_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"] + 5)
    out = p("results") / STAGE
    out.mkdir(parents=True, exist_ok=True)
    arr = load_arrays(cfg)
    x_all = arr["steps"]
    part = pd.read_csv(p(cfg["paths"]["processed"]) / "participants.tsv", sep="\t")
    tr = part[part.reference & (part.cycle_pn == 7) & (part.split == "train")]
    tr_strata = stratum_labels(tr)
    curves = population_curves(x_all[tr.row.values], tr_strata)
    np.savez(p(cfg["paths"]["processed"]) / "pop_curves_c7train.npz", **curves)
    sub = tr.sample(600, random_state=cfg["seed"])
    k_eb, k_grid = tune_k(x_all[sub.row.values], stratum_labels(sub), curves, rng)
    donor_days = x_all[tr.row.values].reshape(-1, 1440)
    donor_strata = np.repeat(tr_strata, 7)

    by_row = part.set_index("row")
    recs = []
    sets = sorted(f.stem for f in (p(cfg["paths"]["processed"]) / "masks").glob("h1_*.npz"))
    for name in sets:
        rows, _, m = load_set(p(cfg["paths"]["processed"]) / "masks" / f"{name}.npz")
        keep = by_row.loc[rows, "cycle_pn"].values == 8
        rows, m = rows[keep], m[keep]
        x = x_all[rows]
        strata = stratum_labels(by_row.loc[rows])
        est = run_model_free(x, m, strata, curves, k_eb, rng=rng, donor_days=donor_days,
                             donor_strata=donor_strata, with_hotdeck=True)
        feats = pd.DataFrame(wear_features(m))
        base = pd.DataFrame({"row": rows, "set": name, "true_steps": by_row.loc[rows, "true_steps"].values,
                             "true_cadence": by_row.loc[rows, "true_cadence"].values,
                             "frac_missing": 1 - m.mean((1, 2))})
        base = pd.concat([base, feats.drop(columns=["frac_observed"])], axis=1)
        for e, (s, c) in est.items():
            d = base.copy()
            d["estimator"] = e
            d["est_steps"], d["est_cadence"] = s, c
            recs.append(d)
        print(name, {e: round(float(np.nanmean(np.abs(s - base.true_steps))), 1) for e, (s, c) in est.items()},
              flush=True)
    long = pd.concat(recs, ignore_index=True)
    long["err_steps"] = long.est_steps - long.true_steps
    long["err_cadence"] = long.est_cadence - long.true_cadence
    long.to_parquet(p(cfg["paths"]["processed"]) / "h1_baseline_errors.parquet")
    write_json({"k_eb": k_eb, "k_grid_mae": k_grid}, out / "eb_tuning.json")
    write_provenance(STAGE, cfg, [p(cfg["paths"]["processed"]) / "masks"],
                     [p(cfg["paths"]["processed"]) / "h1_baseline_errors.parquet"], extra={"k_eb": k_eb})


if __name__ == "__main__":
    main()
