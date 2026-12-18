"""General-purpose deep imputation models as alternatives to WearRecover: SAITS (self-attention imputation,
point estimate) and CSDI (conditional score-based diffusion imputation, predictive samples). Both are trained
on the 2011-2012 training participants with the same mixture of missingness structures as WearRecover, see
the same per-period information, and predict the 2011-2012 calibration weeks and the 2013-2014 test weeks."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.data import load_arrays  # noqa: E402
from lib.deepimp import N_CH, Scaler, model_input, period_features, weekly_steps  # noqa: E402
from lib.estimators import e0_observed_sum  # noqa: E402
from lib.predictor import QN  # noqa: E402
from lib.repro import load_config, p, set_global_seed, write_json, write_provenance  # noqa: E402
from lib.runest import stratum_labels  # noqa: E402
from lib.trainmasks import permute_days, sample_training_masks  # noqa: E402

STAGE = "16_deep_imputation"


def load_set(path):
    z = np.load(path)
    m = np.unpackbits(z["bits"], axis=1)[:, :7 * 1440].astype(bool).reshape(-1, 7, 1440)
    return z["rows"], z["rep"], m


def train_with_given_masks():
    """PyPOTS draws its own random training masks unless the complete series (X_ori) is supplied with the
    masked one; supplying both makes the models learn to fill the missingness structures given here."""
    import pypots.imputation.csdi.model as cm
    import pypots.imputation.saits.model as sm
    for mod, name in [(sm, "DatasetForSAITS"), (cm, "DatasetForCSDI")]:
        orig = getattr(mod, name)

        def wrapped(data, *args, _orig=orig, **kw):
            if isinstance(data, dict) and "X_ori" in data:
                kw["return_X_ori"] = True
            return _orig(data, *args, **kw)
        setattr(mod, name, wrapped)


def build_model(kind, n_steps, cfg, device, outd, loss_name):
    c = cfg["deep"][kind]
    loss = {}
    if kind == "saits":
        from pypots.nn.modules.loss import MAE, MSE
        loss = {"training_loss": {"mae": MAE, "mse": MSE}[loss_name]}
    common = dict(n_steps=n_steps, n_features=N_CH, batch_size=c["batch_size"], epochs=c["epochs"],
                  patience=c["patience"], device=device, saving_path=str(outd), model_saving_strategy="best",
                  verbose=True)
    if kind == "saits":
        from pypots.imputation import SAITS
        return SAITS(n_layers=c["n_layers"], d_model=c["d_model"], n_heads=c["n_heads"], d_k=c["d_k"], d_v=c["d_v"],
                     d_ffn=c["d_ffn"], dropout=c["dropout"], **loss, **common)
    from pypots.imputation import CSDI
    return CSDI(n_layers=c["n_layers"], n_heads=c["n_heads"], n_channels=c["n_channels"],
                d_time_embedding=c["d_time_embedding"], d_feature_embedding=c["d_feature_embedding"],
                d_diffusion_embedding=c["d_diffusion_embedding"], n_diffusion_steps=c["n_diffusion_steps"], **common)


def predict_set(model, kind, x, m, strata, curves, scaler, period, n_samp, target, batch=512):
    out = []
    for a in range(0, len(x), batch):
        f, full, frac, obs = period_features(x[a:a + batch], m[a:a + batch], strata[a:a + batch], curves, period, target)
        X = model_input(f, full, scaler)
        if kind == "saits":
            z = model.predict({"X": X})["imputation"][..., 0]
            out.append(weekly_steps(z, full, frac, obs, f, scaler, target)[:, None])
        else:
            z = model.predict({"X": X}, n_sampling_times=n_samp)["imputation"][..., 0]  # (B,S,T)
            out.append(weekly_steps(z, full[:, None], frac[:, None], obs[:, None], f[:, None], scaler, target))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["saits", "csdi"], required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--sets", default="c7_cal_M5,c8_test_M5")
    ap.add_argument("--target", choices=["linear", "log"], default=None, help="default: deep.<model>.target")
    ap.add_argument("--loss", choices=["mse", "mae"], default=None, help="SAITS only; default: deep.saits.loss")
    a = ap.parse_args()
    cfg = load_config()
    c = cfg["deep"]
    set_global_seed(cfg["seed"] + 16)
    from pypots.utils.random import set_random_seed
    set_random_seed(cfg["seed"] + 16)
    rng = np.random.default_rng(cfg["seed"] + 16)
    proc = p(cfg["paths"]["processed"])
    res = p("results") / STAGE
    res.mkdir(parents=True, exist_ok=True)
    period = c[a.model].get("period_min", c["period_min"])
    target = a.target or c[a.model].get("target", "linear")
    loss_name = a.loss or c[a.model].get("loss", "mae")
    tag = f"{a.model}_{target}"
    outd = proc / "models" / f"dev7_{tag}"
    outd.mkdir(parents=True, exist_ok=True)
    n_steps = 7 * 1440 // period
    arr = load_arrays(cfg)
    x_all = arr["steps"]
    m_all = arr["obs"]
    part = pd.read_csv(proc / "participants.tsv", sep="\t")
    ref = part[part.reference & (part.cycle_pn == 7)]
    tr = ref[ref.split == "train"]
    don = part[part.incomplete & (part.cycle_pn == 7) & (part.split == "train")]
    donors = (m_all[don.row.values], stratum_labels(don))
    z = np.load(proc / "models" / "dev7" / "pop_curves.npz")
    curves = {k: z[k] for k in z.files}

    t0 = time.time()
    xtr, st_tr = x_all[tr.row.values], stratum_labels(tr)
    F, FULL = [], []
    for _ in range(c["train_draws"]):
        xs = permute_days(rng, xtr)
        m = sample_training_masks(rng, xs, st_tr, *donors)
        f, full, _, _ = period_features(xs, m, st_tr, curves, period, target)
        F.append(f); FULL.append(full)
    F, FULL = np.concatenate(F), np.concatenate(FULL)
    scaler = Scaler(F)
    rows_v, _, m_v = load_set(proc / "masks" / "c7_val_M5.npz")
    pv = part.set_index("row").loc[rows_v]
    fv, fullv, _, _ = period_features(x_all[rows_v], m_v, stratum_labels(pv), curves, period, target)
    train = {"X": model_input(F, FULL, scaler), "X_ori": scaler.fwd(F)}
    val = {"X": model_input(fv, fullv, scaler), "X_ori": scaler.fwd(fv)}
    print(f"data {len(F)} train / {len(fv)} val weeks, {n_steps} periods, {time.time() - t0:.0f}s", flush=True)

    train_with_given_masks()
    model = build_model(a.model, n_steps, cfg, a.device, outd, loss_name)
    t1 = time.time()
    model.fit(train, val)
    train_s = time.time() - t1
    model.save(str(outd / f"{a.model}.pypots"), overwrite=True)
    np.savez(outd / "scaler.npz", mu=scaler.mu, sd=scaler.sd)

    pset = part.set_index("row", drop=False)
    written = []
    for name in a.sets.split(","):
        rows, rep, m = load_set(proc / "masks" / f"{name}.npz")
        if "test" in name and "test_reps" in c[a.model]:
            keep = np.isin(rep, c[a.model]["test_reps"])
            rows, rep, m = rows[keep], rep[keep], m[keep]
        df = pset.loc[rows]
        t2 = time.time()
        W = predict_set(model, a.model, x_all[rows], m, stratum_labels(df), curves, scaler, period,
                        c["csdi"]["n_samples"], target)
        floor = e0_observed_sum(x_all[rows], m)
        W = np.maximum(W, floor[:, None])
        o = pd.DataFrame({"row": rows, "rep": rep})
        col = a.model.upper()
        if a.model == "saits":
            o[f"{col}_s"] = W[:, 0]
        else:
            Q = np.quantile(W, np.array(cfg["quantiles"]), axis=1).T
            for j, q in enumerate(QN):
                o[f"{col}_s_{q}"] = Q[:, j]
            o[f"{col}_s"] = W.mean(1)
        o["true_steps"] = df.true_steps.values
        f = proc / "preds" / f"dev7_{name}_{tag}.parquet"
        o.to_parquet(f)
        written.append(f)
        print(name, len(o), f"{time.time() - t2:.0f}s", flush=True)
    write_json({"model": a.model, "target": target, "loss": loss_name if a.model == "saits" else "diffusion", "period_min": period, "n_train_weeks": int(len(F)), "train_seconds": round(train_s),
                "n_params": int(sum(t.numel() for t in model.model.parameters()))}, res / f"meta_{tag}.json")
    write_provenance(f"{STAGE}/{tag}", cfg, [proc / "participants.tsv"], written)


if __name__ == "__main__":
    main()
