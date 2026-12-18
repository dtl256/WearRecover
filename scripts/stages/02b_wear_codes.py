"""Share of recorded minutes in each wear status (PAXPREDM) on days 2-8 among adults with a device record,
weighted by the four-year examination weight; and the steps recorded in minutes of undetermined status."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.repro import load_config, p, set_global_seed, write_json, write_provenance  # noqa: E402

STAGE = "02b_wear_codes"


def main():
    cfg = load_config()
    set_global_seed(cfg["seed"])
    proc = p(cfg["paths"]["processed"])
    z = np.load(proc / "arrays_2011_2014.npz")
    part = pd.read_csv(proc / "participants.tsv", sep="\t").set_index("row", drop=False)
    rows = part.row[part.device_adult.astype(bool)].values
    w = part.loc[rows, "wt_mec4"].values
    present = z["present"][rows][:, :, None]
    predm, steps = z["predm"][rows], z["steps"][rows]
    rec = np.broadcast_to(present, predm.shape)
    out = {}
    tot = (rec.sum((1, 2)) * w).sum()
    for code, lab in [(1, "wake_wear"), (2, "sleep_wear"), (3, "non_wear"), (4, "undetermined")]:
        out[f"share_{lab}"] = float(((rec & (predm == code)).sum((1, 2)) * w).sum() / tot)
    und = rec & (predm == 4)
    out["share_steps_in_undetermined"] = float(((np.where(und, steps, 0).sum((1, 2))) * w).sum()
                                               / ((np.where(rec, steps, 0).sum((1, 2))) * w).sum())
    out["share_adults_any_undetermined"] = float((w * (und.sum((1, 2)) > 0)).sum() / w.sum())
    o = p("results") / STAGE
    o.mkdir(parents=True, exist_ok=True)
    write_json(out, o / "summary.json")
    print(out)
    write_provenance(STAGE, cfg, [proc / "arrays_2011_2014.npz"], [o / "summary.json"])


if __name__ == "__main__":
    main()
