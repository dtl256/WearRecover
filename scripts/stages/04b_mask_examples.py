"""Export example masks (one 2013-2014 reference participant) as 7 x 96 observed-fraction grids for Figure 3."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.repro import load_config, p, set_global_seed, write_provenance  # noqa: E402

STAGE = "04b_mask_examples"


def main():
    cfg = load_config()
    set_global_seed(cfg["seed"])
    proc = p(cfg["paths"]["processed"])
    part = pd.read_csv(proc / "participants.tsv", sep="\t").set_index("row")
    out = p("results") / STAGE
    out.mkdir(parents=True, exist_ok=True)
    rows_out = []
    for name in ["h1_M1_20", "h1_M2_20", "h1_M3_20", "h1_M4_20", "h1_M6_20", "h1_M5"]:
        z = np.load(proc / "masks" / f"{name}.npz")
        rows = z["rows"]
        k = int(np.flatnonzero(part.loc[rows, "cycle_pn"].values == 8)[0]) if name != "h1_M5" else None
        m = np.unpackbits(z["bits"], axis=1)[:, :10080].astype(bool).reshape(-1, 7, 1440)
        if name == "h1_M5":  # an empirical mask with missingness close to 20%
            c8 = np.flatnonzero(part.loc[rows, "cycle_pn"].values == 8)
            fr = 1 - m[c8].mean((1, 2))
            k = int(c8[np.argmin(np.abs(fr - 0.2))])
        g = m[k].reshape(7, 96, 15).mean(2)
        for d in range(7):
            for b in range(96):
                rows_out.append({"mask": name, "day": d + 1, "bin15": b, "observed": g[d, b]})
    pd.DataFrame(rows_out).to_csv(out / "mask_examples.tsv", sep="\t", index=False)
    write_provenance(STAGE, cfg, [proc / "masks"], [out / "mask_examples.tsv"])


if __name__ == "__main__":
    main()
