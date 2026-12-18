"""Train the learned estimators on one development cycle (--dev 7 for 2011-2012, 8 for 2013-2014):
gradient-boosted quantile regression (E6) and WearRecover (E7). Masks are redrawn every epoch."""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.data import load_arrays, peak30  # noqa: E402
from lib.featurize import featurize  # noqa: E402
from lib.repro import load_config, p, set_global_seed, write_json, write_provenance  # noqa: E402
from lib.runest import population_curves, stratum_labels  # noqa: E402
from lib.trainmasks import permute_days, sample_training_masks  # noqa: E402
from lib.wr_model import WearRecover, pinball, predict  # noqa: E402

STAGE = "07_train"


def load_set(path):
    z = np.load(path)
    m = np.unpackbits(z["bits"], axis=1)[:, :7 * 1440].astype(bool).reshape(-1, 7, 1440)
    return z["rows"], z["rep"], m


def cov_array(df):
    return df[["age", "female", "BMXBMI"]].values.astype(float)


def make_batch(rng, x, strata, cov, donors, curves, k_eb, reps):
    xs = np.repeat(x, reps, 0)
    st = np.repeat(strata, reps)
    cv = np.repeat(cov, reps, 0)
    xs = permute_days(rng, xs)
    m = sample_training_masks(rng, xs, st, *donors)
    pt, sc, fl = featurize(xs, m, cv, st, curves, k_eb)
    y = np.column_stack([xs.sum((1, 2)) / 7, np.partition(xs, -30, 2)[:, :, -30:].mean(2).mean(1)])
    return pt, sc, fl, y.astype(np.float32)


def train_gbm(sc, fl, y, sc_v, fl_v, y_v, qs, cfg):
    import lightgbm as lgb
    models = {}
    for t, name in enumerate(["steps", "cadence"]):
        for q in qs:
            mdl = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=cfg["gbm"]["n_estimators"],
                                    learning_rate=cfg["gbm"]["learning_rate"], num_leaves=cfg["gbm"]["num_leaves"],
                                    min_child_samples=cfg["gbm"]["min_child_samples"], subsample=0.8,
                                    subsample_freq=1, colsample_bytree=0.8, random_state=cfg["seed"], verbose=-1, n_jobs=16)
            mdl.fit(sc, y[:, t] - fl[:, t], eval_set=[(sc_v, y_v[:, t] - fl_v[:, t])],
                    callbacks=[lgb.early_stopping(50, verbose=False)])
            models[(name, q)] = mdl
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, default=7)
    ap.add_argument("--steps", default="main", help="step algorithm: main (self-supervised) or vsrev")
    a = ap.parse_args()
    tag = f"dev{a.dev}" + ("" if a.steps == "main" else f"_{a.steps}")
    cfg = load_config()
    set_global_seed(cfg["seed"] + a.dev)
    rng = np.random.default_rng(cfg["seed"] + a.dev)
    proc = p(cfg["paths"]["processed"])
    outd = proc / "models" / tag
    outd.mkdir(parents=True, exist_ok=True)
    res = p("results") / STAGE
    res.mkdir(parents=True, exist_ok=True)
    arr = load_arrays(cfg) if a.steps == "main" else load_arrays(cfg, steps_source=a.steps)
    x_all, m_all = arr["steps"], arr["obs"]
    part = pd.read_csv(proc / "participants.tsv", sep="\t")
    ref = part[part.reference & (part.cycle_pn == a.dev)]
    tr, va = ref[ref.split == "train"], ref[ref.split == "val"]
    don = part[part.incomplete & (part.cycle_pn == a.dev) & (part.split == "train")]
    donors = (m_all[don.row.values], stratum_labels(don))
    curves = population_curves(x_all[tr.row.values], stratum_labels(tr))
    np.savez(outd / "pop_curves.npz", **curves)
    import json
    k_eb = json.loads((p("results") / "05_structure_baselines" / "eb_tuning.json").read_text())["k_eb"]
    qs = np.array(cfg["quantiles"], dtype=np.float32)

    # validation data: fixed empirical masks (val split) plus one fixed draw of the training mixture
    rows_v, _, m_v = load_set(proc / "masks" / f"c{a.dev}_val_M5.npz")
    pv = part.set_index("row").loc[rows_v]
    xv = x_all[rows_v]
    pt_v, sc_v, fl_v = featurize(xv, m_v, cov_array(pv), stratum_labels(pv), curves, k_eb)
    y_v = np.column_stack([xv.sum((1, 2)) / 7, peak30(xv)]).astype(np.float32)
    vrng = np.random.default_rng(99)
    pt_v2, sc_v2, fl_v2, y_v2 = make_batch(vrng, x_all[va.row.values], stratum_labels(va), cov_array(va),
                                           donors, curves, k_eb, 4)

    xtr, st_tr, cv_tr = x_all[tr.row.values], stratum_labels(tr), cov_array(tr)
    # gradient boosting on 20 masked copies per training participant
    t0 = time.time()
    g = [make_batch(rng, xtr, st_tr, cv_tr, donors, curves, k_eb, 4) for _ in range(5)]
    sc_g, fl_g, y_g = (np.concatenate([b[i] for b in g]) for i in (1, 2, 3))
    gbm = train_gbm(sc_g, fl_g, y_g, np.concatenate([sc_v, sc_v2]), np.concatenate([fl_v, fl_v2]),
                    np.concatenate([y_v, y_v2]), qs, cfg)
    pickle.dump(gbm, open(outd / "gbm.pkl", "wb"))
    print(f"gbm done {time.time() - t0:.0f}s", flush=True)

    dev = torch.device("cuda")
    mc = cfg["model"]
    model = WearRecover(pt_v.shape[-1], sc_v.shape[-1], len(qs), mc["d_model"], mc["n_heads"],
                        mc["intra_layers"], mc["inter_layers"], mc["dropout"]).to(dev)
    n_par = sum(q.numel() for q in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=mc["lr"], weight_decay=mc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, mc["epochs"])
    qt = torch.as_tensor(qs, device=dev)
    best, bad, log = np.inf, 0, []
    for ep in range(mc["epochs"]):
        model.train()
        pt, sc, fl, y = make_batch(rng, xtr, st_tr, cv_tr, donors, curves, k_eb, 4)
        perm = rng.permutation(len(pt))
        tl = []
        for b in range(0, len(perm), mc["batch"]):
            i = perm[b:b + mc["batch"]]
            tt = [torch.as_tensor(v[i], device=dev) for v in (pt, sc, fl, y)]
            s, c = model(*tt[:3])
            loss = pinball(s / 1000, tt[3][:, 0] / 1000, qt) + pinball(c / 10, tt[3][:, 1] / 10, qt)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl.append(loss.item())
        sched.step()
        vl = 0
        for P, S, Fl, Y in [(pt_v, sc_v, fl_v, y_v), (pt_v2, sc_v2, fl_v2, y_v2)]:
            s, c = predict(model, P, S, Fl, dev)
            s, c, Y = torch.as_tensor(s), torch.as_tensor(c), torch.as_tensor(Y)
            vl += (pinball(s / 1000, Y[:, 0] / 1000, torch.as_tensor(qs)) +
                   pinball(c / 10, Y[:, 1] / 10, torch.as_tensor(qs))).item() / 2
        log.append({"epoch": ep, "train_loss": float(np.mean(tl)), "val_loss": vl})
        print(log[-1], flush=True)
        if vl < best - 1e-4:
            best, bad = vl, 0
            torch.save(model.state_dict(), outd / "wearrecover.pt")
        else:
            bad += 1
            if bad >= mc["patience"]:
                break
    pd.DataFrame(log).to_csv(res / f"training_log_{tag}.tsv", sep="\t", index=False)
    meta = {"n_params": n_par, "best_val_loss": best, "epochs_run": len(log), "k_eb": k_eb,
            "n_patch_feat": int(pt_v.shape[-1]), "n_scalar": int(sc_v.shape[-1]),
            "n_train": len(tr), "n_val": len(va)}
    write_json(meta, outd / "meta.json")
    write_json(meta, res / f"meta_{tag}.json")
    write_provenance(f"{STAGE}/{tag}", cfg, [proc / "participants.tsv"], [outd / "wearrecover.pt", outd / "gbm.pkl"],
                     extra=meta)


if __name__ == "__main__":
    main()
