"""Build per-participant minute arrays (days 2-8) and the covariate table for NHANES 2011-2014.

Outputs (data/processed):
  arrays_2011_2014.npz  steps (N,7,1440) float32 SSL steps; obs (N,7,1440) bool observed wear;
                        predm (N,7,1440) int8; flag (N,7,1440) bool; troiano (N,7,1440) bool;
                        vsrev (N,7,1440) float32; dow (N,7) int8; present (N,7) bool
  covariates_2011_2014.tsv  one row per participant with a device record
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.repro import load_config, p, set_global_seed, write_provenance  # noqa: E402

STAGE = "01_build_arrays"


def read_minute_file(path: Path, seqn_index: dict, days: list[int], dtype) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (values (N,7,1440), present (N,7), dow (N,7)); missing cells are NaN."""
    n = len(seqn_index)
    vals = np.full((n, len(days), 1440), np.nan, dtype=np.float32)
    present = np.zeros((n, len(days)), bool)
    dow = np.zeros((n, len(days)), np.int8)
    day_slot = {d: k for k, d in enumerate(days)}
    mincols = [f"min_{i:04d}" for i in range(1, 1441)]
    for chunk in pd.read_csv(path, chunksize=20000, dtype={"SEQN": str}, na_values=["NA"], low_memory=False):
        chunk = chunk[chunk.PAXDAYM.isin(days)]
        rows = chunk.SEQN.astype(float).astype(int).map(seqn_index)
        keep = rows.notna().values
        chunk, rows = chunk[keep], rows[keep].astype(int).values
        slots = chunk.PAXDAYM.map(day_slot).values
        block = chunk[mincols]
        if block.dtypes.iloc[0] == object:  # logical TRUE/FALSE columns
            block = block.replace({"TRUE": 1.0, "FALSE": 0.0, True: 1.0, False: 0.0})
        vals[rows, slots] = block.to_numpy(dtype=np.float32, na_value=np.nan)
        present[rows, slots] = True
        dow[rows, slots] = chunk.PAXDAYWM.values
    return vals.astype(dtype) if dtype is not np.float32 else vals, present, dow


def covariates(raw: Path) -> pd.DataFrame:
    out = []
    for sfx, cyc in [("G", 7), ("H", 8)]:
        demo = pd.read_sas(raw / f"cdc/DEMO_{sfx}.xpt", format="xport")
        bmx = pd.read_sas(raw / f"cdc/BMX_{sfx}.xpt", format="xport")[["SEQN", "BMXBMI"]]
        hsq = pd.read_sas(raw / f"cdc/HSQ_{sfx}.xpt", format="xport")[["SEQN", "HSD010"]]
        paq = pd.read_sas(raw / f"cdc/PAQ_{sfx}.xpt", format="xport")[["SEQN", "PAQ650", "PAQ665"]]
        pax = pd.read_sas(raw / f"cdc/PAXHD_{sfx}.xpt", format="xport")[["SEQN", "PAXSTS"]]
        d = demo[["SEQN", "RIAGENDR", "RIDAGEYR", "RIDRETH3", "DMDEDUC2", "INDFMPIR", "WTMEC2YR",
                  "SDMVPSU", "SDMVSTRA", "RIDSTATR"]].merge(bmx, on="SEQN", how="left") \
            .merge(hsq, on="SEQN", how="left").merge(paq, on="SEQN", how="left").merge(pax, on="SEQN", how="left")
        d["cycle"] = cyc
        out.append(d)
    d = pd.concat(out, ignore_index=True)
    d["SEQN"] = d.SEQN.astype(int)
    return d


def main() -> None:
    cfg = load_config()
    set_global_seed(cfg["seed"])
    raw, proc = p(cfg["paths"]["raw"]), p(cfg["paths"]["processed"])
    proc.mkdir(parents=True, exist_ok=True)
    subj = pd.read_csv(raw / "physionet/subject-info.csv")
    subj["SEQN"] = subj.SEQN.astype(int)
    subj = subj.sort_values("SEQN").reset_index(drop=True)
    idx = {s: i for i, s in enumerate(subj.SEQN)}
    days = cfg["days"]
    pn = raw / "physionet"
    steps, present, dow = read_minute_file(pn / "nhanes_1440_scsslsteps.csv.xz", idx, days, np.float32)
    predm, pres2, _ = read_minute_file(pn / "nhanes_1440_PAXPREDM.csv.xz", idx, days, np.float32)
    flag, _, _ = read_minute_file(pn / "nhanes_1440_PAXFLGSM.csv.xz", idx, days, np.float32)
    troi, _, _ = read_minute_file(pn / "nhanes_1440_troianowear.csv.xz", idx, days, np.float32)
    vsrev, _, _ = read_minute_file(pn / "nhanes_1440_vsrevsteps.csv.xz", idx, days, np.float32)
    codes = cfg["wear"]["observed_codes"]
    obs = np.isin(np.nan_to_num(predm, nan=0).astype(np.int8), codes)
    if cfg["wear"]["flag_is_missing"]:
        obs &= ~(np.nan_to_num(flag, nan=0) > 0)
    obs &= ~np.isnan(steps)
    np.savez_compressed(proc / "arrays_2011_2014.npz", steps=np.nan_to_num(steps, nan=0.0), obs=obs,
                        predm=np.nan_to_num(predm, nan=0).astype(np.int8),
                        flag=np.nan_to_num(flag, nan=0) > 0, troiano=np.nan_to_num(troi, nan=0) > 0,
                        vsrev=np.nan_to_num(vsrev, nan=0.0), dow=dow, present=present,
                        seqn=subj.SEQN.values)
    cov = covariates(raw)
    cov = subj.merge(cov, on="SEQN", how="left")
    cov["n_days_present"] = present.sum(1)
    cov["obs_minutes"] = obs.sum((1, 2))
    cov.to_csv(proc / "covariates_2011_2014.tsv", sep="\t", index=False)
    summ = {"n_participants": int(len(subj)), "by_cycle": subj.data_release_cycle.value_counts().to_dict(),
            "mean_obs_minutes_per_day_present": float(obs.sum((1, 2)).sum() / present.sum()),
            "steps_rows_present": int(present.sum()), "predm_rows_present": int(pres2.sum())}
    print(summ)
    write_provenance(STAGE, cfg, [pn / "nhanes_1440_scsslsteps.csv.xz", pn / "nhanes_1440_PAXPREDM.csv.xz"],
                     [proc / "arrays_2011_2014.npz", proc / "covariates_2011_2014.tsv"], extra=summ)


if __name__ == "__main__":
    main()
