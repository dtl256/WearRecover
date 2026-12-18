"""Reference cohort (adults with complete wear on all seven days), participant-level splits within each
cycle, empirical-mask donor pools, and propensity of entering the reference cohort."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.data import load_arrays, load_covariates, peak30  # noqa: E402
from lib.estimators import e1_rate_scaled  # noqa: E402
from lib.repro import load_config, p, set_global_seed, write_json, write_provenance  # noqa: E402

STAGE = "03_reference"
PROP_COVS = ["age_group", "female", "race", "pir_group", "education", "bmi_group", "health"]


def assign_split(rng, n, frac):
    lab = np.array(["train"] * n, dtype=object)
    perm = rng.permutation(n)
    n_val, n_cal = int(round(frac["val"] * n)), int(round(frac["cal"] * n))
    lab[perm[:n_val]] = "val"
    lab[perm[n_val:n_val + n_cal]] = "cal"
    return lab


def main():
    cfg = load_config()
    set_global_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    out = p("results") / STAGE
    out.mkdir(parents=True, exist_ok=True)
    arr = load_arrays(cfg)
    cov = load_covariates(cfg)
    m, x = arr["obs"], arr["steps"]
    device = arr["present"].any(1)
    adult = (cov.age >= cfg["adult_age"]).values
    per_day = m.sum(2)
    tiers = cfg["reference"]["tiers"]
    tier = np.full(len(cov), "", dtype=object)
    for t in ["C", "B", "A"]:
        tier[(per_day >= tiers[t]).all(1) & arr["present"].all(1)] = t
    pool = adult & device
    counts = {f"{t}_{c}": int((pool & (tier == t) & (cov.cycle_pn == c)).sum()) for t in "ABC" for c in [7, 8]}
    # strictest tier meeting the size requirement in the test cycle
    chosen = next(t for t in "ABC" if (pool & np.isin(tier, list("ABC"[: "ABC".index(t) + 1]))
                                       & (cov.cycle_pn == 8)).sum() >= cfg["reference"]["min_n_test_cycle"])
    ref = pool & (tier == chosen)

    df = cov[["SEQN", "cycle_pn", "age", "female", "age_group", "race", "pir_group", "education", "bmi_group",
              "health", "wt_mec2", "wt_mec4", "stratum", "psu", "INDFMPIR", "BMXBMI"]].copy()
    df["row"] = np.arange(len(cov))
    df["device_adult"] = pool
    df["reference"] = ref
    df["incomplete"] = pool & ~(per_day == 1440).all(1)
    df["observed_rate_steps"] = np.nan
    df.loc[pool, "observed_rate_steps"] = e1_rate_scaled(x[pool], m[pool])
    df["split"] = ""
    for c in [7, 8]:
        for grp in ["reference", "incomplete"]:
            idx = np.flatnonzero(df[grp].values & (df.cycle_pn == c).values)
            df.loc[df.index[idx], "split"] = assign_split(rng, len(idx), cfg["split"]["frac"])
    # truths for reference participants
    df["true_steps"] = np.nan
    df["true_cadence"] = np.nan
    df.loc[ref, "true_steps"] = x[ref].sum((1, 2)) / 7
    df.loc[ref, "true_cadence"] = peak30(x[ref])

    # propensity of reference membership among device adults, per cycle
    df["p_ref"] = np.nan
    for c in [7, 8]:
        s = pool & (df.cycle_pn == c).values
        X = pd.get_dummies(df.loc[s, PROP_COVS].astype(str), drop_first=True).astype(float)
        X["log_rate"] = np.log1p(df.loc[s, "observed_rate_steps"].fillna(0))
        lr = LogisticRegression(max_iter=2000, C=1.0).fit(X, df.loc[s, "reference"])
        df.loc[s, "p_ref"] = lr.predict_proba(X)[:, 1]
    df["w_ref"] = np.where(df.reference, 1.0 / df.p_ref, np.nan)
    df.to_csv(p(cfg["paths"]["processed"]) / "participants.tsv", sep="\t", index=False)

    comp = []
    for c in [7, 8]:
        s = pool & (df.cycle_pn == c).values
        for v in ["age", "female", "BMXBMI", "INDFMPIR", "observed_rate_steps"]:
            a, b = df.loc[s & ref, v], df.loc[s & ~ref, v]
            comp.append({"cycle": c, "variable": v, "reference_mean": a.mean(), "others_mean": b.mean(),
                         "smd": (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)})
    pd.DataFrame(comp).to_csv(out / "reference_vs_others.tsv", sep="\t", index=False)
    summ = {"tier_counts": counts, "chosen_tier": chosen,
            "n_reference": {str(c): int((ref & (df.cycle_pn == c)).sum()) for c in [7, 8]},
            "split_counts": {f"{a}_{b}": int(v) for (a, b), v in df[df.reference].groupby(["cycle_pn", "split"]).size().items()},
            "n_incomplete_donors": {str(c): int((df.incomplete & (df.cycle_pn == c)).sum()) for c in [7, 8]},
            "G2_pass": bool((ref & (df.cycle_pn == 8)).sum() >= cfg["reference"]["min_n_test_cycle"])}
    write_json(summ, out / "reference_summary.json")
    print(summ)
    print(pd.DataFrame(comp).to_string())
    write_provenance(STAGE, cfg, [p(cfg["paths"]["processed"]) / "arrays_2011_2014.npz"],
                     [p(cfg["paths"]["processed"]) / "participants.tsv", out / "reference_summary.json"], extra=summ)


if __name__ == "__main__":
    main()
