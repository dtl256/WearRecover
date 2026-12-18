"""External data: NHANES 2005-2006 hip-worn ActiGraph 7164 (waking-hours protocol), minute steps.

The 10,080 recorded minutes are placed on a clock-aligned 7 x 1,440 grid (minute-of-day from PAXHOUR and
PAXMINUT; calendar day modulo 7, so the partial first and last calendar days fill one slot together).
Wear is defined by the Troiano algorithm: non-wear = >= 60 min of zero counts, allowing up to 2 minutes
with 1-100 counts. Minutes failing calibration or reliability status, or carrying the 32767 sentinel, are treated as
unobserved with zero steps."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.repro import load_config, p, set_global_seed, write_json, write_provenance  # noqa: E402

STAGE = "12_external_build"


def _runs(mask):
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def troiano_wear(counts: np.ndarray) -> np.ndarray:
    """counts: (10080,) in recording order. Returns wear (True) per minute."""
    zero = counts == 0
    small = (counts > 0) & (counts <= 100)
    brk = ~(zero | small)
    s0, e0 = _runs(small)
    for a, b in zip(s0, e0):
        if b - a > 2:  # three or more consecutive small-count minutes end a non-wear bout
            brk[a:b] = True
    wear = np.ones(len(counts), bool)
    s1, e1 = _runs(~brk)
    for a, b in zip(s1, e1):
        z = np.flatnonzero(zero[a:b])
        if len(z) == 0:
            continue
        a2, b2 = a + z[0], a + z[-1] + 1  # bouts start and end on a zero-count minute
        if b2 - a2 >= 60:
            wear[a2:b2] = False
    return wear


def main():
    cfg = load_config()
    set_global_seed(cfg["seed"])
    raw, proc = p(cfg["paths"]["raw"]), p(cfg["paths"]["processed"])
    out = p("results") / STAGE
    out.mkdir(parents=True, exist_ok=True)
    cols = ["SEQN", "PAXSTAT", "PAXCAL", "PAXN", "PAXHOUR", "PAXMINUT", "PAXINTEN", "PAXSTEP"]
    recs = {}
    for ch in pd.read_sas(raw / "cdc/paxraw_d.xpt", format="xport", chunksize=500000):
        ch = ch[cols]
        for s, g in ch.groupby("SEQN"):
            recs.setdefault(int(s), []).append(g.values)
    seqns = sorted(recs)
    N = len(seqns)
    steps = np.zeros((N, 7, 1440), np.float32)
    obs = np.zeros((N, 7, 1440), bool)
    for k, s in enumerate(seqns):
        v = np.concatenate(recs[s])
        v = v[np.argsort(v[:, 3])]
        v = np.where(v < 1e-50, 0, v)  # SAS missing-as-tiny artefact
        good = (v[:, 1] == 1) & (v[:, 2] == 1) & (v[:, 7] < 1000) & np.isfinite(v[:, 7])
        wear = troiano_wear(v[:, 6]) & good
        mod = (v[:, 4] * 60 + v[:, 5]).astype(int)
        start = mod[0]
        cal_day = ((v[:, 3].astype(int) - 1 + start) // 1440) % 7
        steps[k, cal_day, mod] = np.where(good, np.nan_to_num(v[:, 7]), 0.0)
        obs[k, cal_day, mod] = wear
        if k % 1000 == 0:
            print(k, flush=True)
    demo = pd.read_sas(raw / "cdc/DEMO_D.xpt", format="xport")
    bmx = pd.read_sas(raw / "cdc/BMX_D.xpt", format="xport")[["SEQN", "BMXBMI"]]
    cov = pd.DataFrame({"SEQN": seqns}).merge(demo[["SEQN", "RIAGENDR", "RIDAGEYR", "INDFMPIR", "WTMEC2YR",
                                                    "SDMVPSU", "SDMVSTRA"]].astype({"SEQN": int}), on="SEQN", how="left")
    cov = cov.merge(bmx.astype({"SEQN": int}), on="SEQN", how="left")
    np.savez_compressed(proc / "external_2005_2006.npz", steps=steps, obs=obs, seqn=np.array(seqns))
    cov.to_csv(proc / "external_2005_2006_cov.tsv", sep="\t", index=False)
    adult = (cov.RIDAGEYR >= cfg["adult_age"]).values
    per_day = obs.sum(2)
    summ = {"n_participants": N, "n_adults": int(adult.sum()),
            "mean_wear_min_per_day_adults": float(per_day[adult].mean()),
            "adults_all7_ge720": int((adult & (per_day >= 720).all(1)).sum()),
            "adults_all7_ge840": int((adult & (per_day >= 840).all(1)).sum()),
            "adults_pass_10h_x4d": int((adult & ((per_day >= 600).sum(1) >= 4)).sum()),
            "mean_steps_per_day_adults_pass": float(steps[adult & ((per_day >= 600).sum(1) >= 4)].sum((1, 2)).mean() / 7)}
    write_json(summ, out / "external_summary.json")
    print(summ)
    write_provenance(STAGE, cfg, [raw / "cdc/paxraw_d.zip"], [proc / "external_2005_2006.npz"], extra=summ)


if __name__ == "__main__":
    main()
