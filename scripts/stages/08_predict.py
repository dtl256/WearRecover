"""Predict every evaluation set with the estimators developed on one cycle (--dev 7 or 8).
  cal/val      development-cycle reference participants with empirical masks
  test         the other cycle's reference participants with empirical masks (independent cycle)
  h1_*         structure library on the 2013-2014 reference cohort (dev 7 only; learned estimators)
  real         every adult with a device record in the other cycle, with their actual wear"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.data import load_arrays  # noqa: E402
from lib.predictor import Predictor  # noqa: E402
from lib.repro import load_config, p, set_global_seed, write_provenance  # noqa: E402

STAGE = "08_predict"


def load_set(path):
    z = np.load(path)
    m = np.unpackbits(z["bits"], axis=1)[:, :7 * 1440].astype(bool).reshape(-1, 7, 1440)
    return z["rows"], z["rep"], m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, default=7)
    ap.add_argument("--only", default="", help="comma-separated mask sets; skips the real-data set")
    a = ap.parse_args()
    cfg = load_config()
    set_global_seed(cfg["seed"])
    other = 15 - a.dev
    proc = p(cfg["paths"]["processed"])
    outd = proc / "preds"
    outd.mkdir(parents=True, exist_ok=True)
    arr = load_arrays(cfg)
    x_all, m_all = arr["steps"], arr["obs"]
    part = pd.read_csv(proc / "participants.tsv", sep="\t").set_index("row", drop=False)
    pr = Predictor(proc / "models" / f"dev{a.dev}", cfg)
    sets = [f"c{a.dev}_cal_M5", f"c{a.dev}_val_M5", f"c{other}_test_M5"]
    if a.dev == 7:
        sets += sorted(f.stem for f in (proc / "masks").glob("h1_*.npz"))
    if a.only:
        sets = a.only.split(",")
    written = []
    for name in sets:
        rows, rep, m = load_set(proc / "masks" / f"{name}.npz")
        if name.startswith("h1_"):
            keep = part.loc[rows, "cycle_pn"].values == 8
            rows, rep, m = rows[keep], rep[keep], m[keep]
        df = part.loc[rows]
        res = pr.run(x_all[rows], m, df, with_model_free=not name.startswith("h1_"))
        res.insert(0, "rep", rep)
        res.insert(0, "row", rows)
        res["true_steps"] = df.true_steps.values
        res["true_cadence"] = df.true_cadence.values
        f = outd / f"dev{a.dev}_{name}.parquet"
        res.to_parquet(f)
        written.append(f)
        print(name, len(res), flush=True)
    if a.only:
        write_provenance(f"{STAGE}/dev{a.dev}_{a.only.replace(',', '_')}", cfg, [proc / "models" / f"dev{a.dev}"], written)
        return
    real = part[part.device_adult & (part.cycle_pn == other)]
    rows = real.row.values
    res = pr.run(x_all[rows], m_all[rows], real)
    res.insert(0, "row", rows)
    f = outd / f"dev{a.dev}_real_c{other}.parquet"
    res.to_parquet(f)
    written.append(f)
    write_provenance(f"{STAGE}/dev{a.dev}", cfg, [proc / "models" / f"dev{a.dev}"], written)


if __name__ == "__main__":
    main()
