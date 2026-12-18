"""Consumer-grade wear masks (heavier, night- and day-structured missingness) for the calibration
participants of 2011-2012 (10 per participant) and all 2013-2014 reference participants (5 each)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.masks import make_masks  # noqa: E402
from lib.repro import load_config, p, set_global_seed, write_provenance  # noqa: E402

STAGE = "04c_masks_consumer"


def main():
    cfg = load_config()
    set_global_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"] + 41)
    proc = p(cfg["paths"]["processed"])
    part = pd.read_csv(proc / "participants.tsv", sep="\t")
    ref = part[part.reference]
    out = []
    for c, split, k in [(7, "cal", 10), (8, None, 5)]:
        t = ref[(ref.cycle_pn == c) & ((ref.split == split) if split else True)]
        rows = np.repeat(t.row.values, k)
        mk = make_masks(rng, "M7", n=len(rows))
        name = f"c{c}_{split or 'test'}_M7"
        np.savez_compressed(proc / "masks" / f"{name}.npz", rows=rows, rep=np.tile(np.arange(k), len(t)),
                            bits=np.packbits(mk.reshape(len(rows), -1), axis=1))
        out.append(proc / "masks" / f"{name}.npz")
    write_provenance(STAGE, cfg, [proc / "participants.tsv"], out)


if __name__ == "__main__":
    main()
