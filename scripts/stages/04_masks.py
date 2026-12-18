"""Mask library for evaluation. Every set is generated with a fixed seed and stored as packed bits.

Sets
  h1_<M>_<f>   all reference participants, structures M1-M4 and M6 at fixed missing fractions
  h1_M5, h1_M7 all reference participants, empirical (same cycle, age-sex matched) and consumer-grade masks
  c<cyc>_<split>_M5  K empirical masks per reference participant of a cycle/split, donors from the same
                     cycle and split (cal/val) or the whole cycle (test use)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.data import load_arrays  # noqa: E402
from lib.masks import make_masks  # noqa: E402
from lib.repro import load_config, p, set_global_seed, write_json, write_provenance  # noqa: E402
from lib.runest import stratum_labels  # noqa: E402

STAGE = "04_masks"


def save(path, rows, masks, rep=None):
    np.savez_compressed(path, rows=rows, rep=(rep if rep is not None else np.zeros(len(rows), int)),
                        bits=np.packbits(masks.reshape(len(rows), -1), axis=1))


def load_set(path):
    z = np.load(path)
    m = np.unpackbits(z["bits"], axis=1)[:, :7 * 1440].astype(bool).reshape(-1, 7, 1440)
    return z["rows"], z["rep"], m


def main():
    cfg = load_config()
    set_global_seed(cfg["seed"])
    arr = load_arrays(cfg)
    part = pd.read_csv(p(cfg["paths"]["processed"]) / "participants.tsv", sep="\t")
    outd = p(cfg["paths"]["processed"]) / "masks"
    outd.mkdir(parents=True, exist_ok=True)
    x_all, m_all = arr["steps"], arr["obs"]
    ref = part[part.reference].reset_index(drop=True)
    rows = ref.row.values
    strata = stratum_labels(ref)
    don = part[part.incomplete].reset_index(drop=True)
    dstrata = stratum_labels(don)
    written = {}

    rng = np.random.default_rng(cfg["seed"])
    for kind in ["M1", "M2", "M3", "M4", "M6"]:
        for f in cfg["masks"]["fractions"]:
            mk = make_masks(rng, kind, x=x_all[rows], n=len(rows), f=f)
            name = f"h1_{kind}_{int(f * 100):02d}"
            save(outd / f"{name}.npz", rows, mk)
            written[name] = float(1 - mk.mean())
    # empirical masks matched on cycle and age-sex stratum
    mk = np.empty((len(rows), 7, 1440), bool)
    for c in [7, 8]:
        t = (ref.cycle_pn == c).values
        d = (don.cycle_pn == c).values
        mk[t] = make_masks(rng, "M5", n=int(t.sum()), donor_masks=m_all[don.row.values[d]],
                           donor_strata=dstrata[d], target_strata=strata[t])
    save(outd / "h1_M5.npz", rows, mk)
    written["h1_M5"] = float(1 - mk.mean())
    mk = make_masks(rng, "M7", n=len(rows))
    save(outd / "h1_M7.npz", rows, mk)
    written["h1_M7"] = float(1 - mk.mean())

    # K empirical masks per participant for validation, calibration and independent testing
    K = {"val": 4, "cal": 10, "test": 5}
    for c in [7, 8]:
        for split in ["val", "cal", "test"]:
            t = (ref.cycle_pn == c).values & ((ref.split == split).values if split != "test" else True)
            d = (don.cycle_pn == c).values & ((don.split == split).values if split != "test" else True)
            r = np.repeat(rows[t], K[split])
            st = np.repeat(strata[t], K[split])
            mk = make_masks(rng, "M5", n=len(r), donor_masks=m_all[don.row.values[d]],
                            donor_strata=dstrata[d], target_strata=st)
            name = f"c{c}_{split}_M5"
            save(outd / f"{name}.npz", r, mk, rep=np.tile(np.arange(K[split]), int(t.sum())))
            written[name] = float(1 - mk.mean())
    write_json(written, p("results") / STAGE / "mask_missing_fractions.json")
    print(written)
    write_provenance(STAGE, cfg, [p(cfg["paths"]["processed"]) / "participants.tsv"],
                     [outd], extra={"sets": len(written)})


if __name__ == "__main__":
    main()
