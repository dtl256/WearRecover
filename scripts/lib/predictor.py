"""Apply every estimator (model-free, gradient boosting, WearRecover) to a set of incomplete weeks and
return one tidy row per week, including what the threshold rules need (per-day wear, valid-day means)."""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
import torch

from .featurize import featurize
from .estimators import observed, valid_day_mean
from .runest import population_curves, run_model_free, stratum_labels  # noqa: F401
from .wearfeat import rule_pass
from .wr_model import WearRecover, predict

H_GRID = sorted(set(range(600, 1441, 60)) | {1368})
QN = ["q05", "q10", "q25", "q50", "q75", "q90", "q95"]


class Predictor:
    def __init__(self, model_dir, cfg, device="cuda"):
        self.cfg = cfg
        z = np.load(model_dir / "pop_curves.npz")
        self.curves = {k: z[k] for k in z.files}
        self.meta = json.loads((model_dir / "meta.json").read_text())
        self.k_eb = self.meta["k_eb"]
        self.gbm = {(k, round(float(q), 3)): v for (k, q), v in pickle.load(open(model_dir / "gbm.pkl", "rb")).items()}
        mc = cfg["model"]
        self.dev = torch.device(device)
        self.wr = WearRecover(self.meta["n_patch_feat"], self.meta["n_scalar"], len(cfg["quantiles"]),
                              mc["d_model"], mc["n_heads"], mc["intra_layers"], mc["inter_layers"], mc["dropout"])
        self.wr.load_state_dict(torch.load(model_dir / "wearrecover.pt", map_location="cpu"))
        self.wr.to(self.dev).eval()

    def learned(self, x, m, cov, strata, batch=2048):
        S, C, GS, GC = [], [], [], []
        for a in range(0, len(x), batch):
            pt, sc, fl = featurize(x[a:a + batch], m[a:a + batch], cov[a:a + batch], strata[a:a + batch],
                                   self.curves, self.k_eb)
            s, c = predict(self.wr, pt, sc, fl, self.dev)
            S.append(s); C.append(c)
            gs = np.column_stack([self.gbm[("steps", round(q, 3))].predict(sc) for q in self.cfg["quantiles"]]) + fl[:, :1]
            gc = np.column_stack([self.gbm[("cadence", round(q, 3))].predict(sc) for q in self.cfg["quantiles"]]) + fl[:, 1:]
            gs = np.maximum(np.sort(gs, 1), fl[:, :1]); gc = np.maximum(np.sort(gc, 1), fl[:, 1:])
            GS.append(gs); GC.append(gc)
        return np.concatenate(S), np.concatenate(C), np.concatenate(GS), np.concatenate(GC)

    def run(self, x, m, df, with_model_free=True, with_hotdeck=False, rng=None, donors=None):
        """x, m: (B,7,1440); df: participant rows aligned with x (needs age, female, BMXBMI, age_group)."""
        strata = stratum_labels(df)
        cov = df[["age", "female", "BMXBMI"]].values.astype(float)
        out = {}
        ws, wc, gs, gc = self.learned(x, m, cov, strata)
        for name, s, c in [("WR", ws, wc), ("GBM", gs, gc)]:
            for j, q in enumerate(QN):
                out[f"{name}_s_{q}"] = s[:, j]
                out[f"{name}_c_{q}"] = c[:, j]
        if with_model_free:
            kw = {}
            if with_hotdeck:
                kw = dict(rng=rng, donor_days=donors[0], donor_strata=donors[1], with_hotdeck=True)
            est = run_model_free(x, m, strata, self.curves, self.k_eb, **kw)
            for k, (s, c) in est.items():
                out[f"{k}_s"], out[f"{k}_c"] = s, c
        per_day = m.sum(2)
        for d in range(7):
            out[f"wear_day{d + 1}"] = per_day[:, d]
        out["ukb_pass"] = rule_pass(m, self.cfg["rules"]["R2"])
        out["frac_missing"] = 1 - m.mean((1, 2))
        o = observed(x, m)
        top = np.partition(o, -30, axis=2)[:, :, -30:].mean(2)
        for h in H_GRID:
            e, nv = valid_day_mean(x, m, h)
            valid = per_day >= h
            out[f"VDh{h}_s"] = e
            out[f"VDh{h}_c"] = np.where(nv > 0, (top * valid).sum(1) / np.maximum(nv, 1), np.nan)
        return pd.DataFrame(out)
