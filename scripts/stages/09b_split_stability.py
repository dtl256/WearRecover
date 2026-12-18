"""H2 robustness of the primary comparison (delta = 500 steps/day, alpha = 10%, real wear patterns).
(1) Selection uncertainty: the whole procedure (split of the calibration participants into a fitting and a
    threshold-testing half, conformal calibration, threshold test, choice of the best wear-time rule) is repeated
    over 100 random splits, and each choice is applied once to the independent cycle.
(2) Comparison at equal achieved error: in the independent cycle, participants are ranked by observed wear time
    (with same-time-of-day imputation, or with the WearRecover estimate) and retained down to the error rate
    actually reached by the WearRecover criterion; participant-level bootstrap gives the interval."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.evalrel import OUT, apply, calibrate, rule_candidates, threshold_rules  # noqa: E402
from lib.repro import load_config, p, set_global_seed, write_json, write_provenance  # noqa: E402

STAGE = "09b_split_stability"


def exceed_rate(sel, est, y, delta, w):
    exc = (np.abs(est - y) > delta) | np.isnan(est)
    return float(np.average(exc[sel], weights=w[sel])) if sel.any() else np.nan


def retention_at_error(rank, est, y, delta, w, target):
    """Largest weighted share of top-ranked weeks whose cumulative error rate stays at or below target."""
    exc = (np.abs(est - y) > delta) | np.isnan(est)
    o = np.argsort(-rank, kind="stable")
    cw, ce = np.cumsum(w[o]), np.cumsum((w * exc)[o])
    ok = np.flatnonzero(ce / cw <= target)
    return float(cw[ok[-1]] / cw[-1]) if len(ok) else 0.0


def matched(test, sel, med, y, delta, w, rng, B=1000):
    k = OUT["steps"][0]
    wear = test[[f"wear_day{d}" for d in range(1, 8)]].values.sum(1).astype(float)
    wear = wear + 1e-6 * np.random.default_rng(0).random(len(wear))
    e2 = test[f"E2_{k}"].values
    groups = test.row.values
    ug, inv = np.unique(groups, return_inverse=True)
    rows_of = [np.flatnonzero(inv == i) for i in range(len(ug))]

    def stat(idx):
        s, m, yy, ww = sel[idx], med[idx], y[idx], w[idx]
        target = exceed_rate(s, m, yy, delta, ww)
        ret_wr = float(np.average(s, weights=ww))
        return (ret_wr, target, retention_at_error(wear[idx], e2[idx], yy, delta, ww, target),
                retention_at_error(wear[idx], m, yy, delta, ww, target))

    est = stat(np.arange(len(y)))
    boot = []
    for _ in range(B):
        pick = rng.integers(0, len(ug), len(ug))
        boot.append(stat(np.concatenate([rows_of[i] for i in pick])))
    boot = np.array(boot)
    out = {"retention_wr": est[0], "exceed_wr": est[1], "retention_wear_e2": est[2], "retention_wear_wrest": est[3]}
    for j, nm in [(2, "e2"), (3, "wrest")]:
        d = boot[:, 0] - boot[:, j]
        out[f"gain_vs_wear_{nm}"] = est[0] - est[j]
        out[f"gain_vs_wear_{nm}_lo"], out[f"gain_vs_wear_{nm}_hi"] = (float(np.quantile(d, 0.025)),
                                                                      float(np.quantile(d, 0.975)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, default=7)
    ap.add_argument("--splits", type=int, default=100)
    a = ap.parse_args()
    cfg = load_config()
    set_global_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"] + 95)
    other = 15 - a.dev
    proc = p(cfg["paths"]["processed"])
    out = p("results") / STAGE / f"dev{a.dev}"
    out.mkdir(parents=True, exist_ok=True)
    part = pd.read_csv(proc / "participants.tsv", sep="\t").set_index("row", drop=False)
    cal = pd.read_parquet(proc / "preds" / f"dev{a.dev}_c{a.dev}_cal_M5.parquet")
    test = pd.read_parquet(proc / "preds" / f"dev{a.dev}_c{other}_test_M5.parquet")
    w_cal, w_test = part.loc[cal.row, "w_ref"].values, part.loc[test.row, "w_ref"].values
    delta, alpha = cfg["targets"]["delta_steps"], cfg["targets"]["alpha"]
    y_t = test[OUT["steps"][1]].values
    rules_t = threshold_rules(test, "steps")

    # (2) equal achieved error, at the primary split
    cb = calibrate(cal, "WR", "steps", delta, alpha, w_cal, cfg["seed"])
    _, med, _, sel = apply(test, "WR", "steps", delta, cb)
    mres = matched(test, sel, med, y_t, delta, w_test, rng)
    write_json(mres, out / "matched_error.json")
    print(mres, flush=True)

    # (1) repeated splits
    rows = []
    for s in range(a.splits):
        seed = cfg["seed"] + 1000 + s
        cb = calibrate(cal, "WR", "steps", delta, alpha, w_cal, seed)
        _, med_t, _, sel_t = apply(test, "WR", "steps", delta, cb)
        med_c = apply(cal, "WR", "steps", delta, cb)[1]
        _, best = rule_candidates(cal, "steps", delta, alpha, w_cal, seed, estimates={"WR": med_c})
        r = {"split": s, "tau": cb["tau"], "ret_wr": float(np.average(sel_t, weights=w_test)),
             "exc_wr": exceed_rate(sel_t, med_t, y_t, delta, w_test), "best_rule": best["all"],
             "same_model_rule": best["WR"]}
        if best["all"] is not None:
            bs, be = rules_t[best["all"]]
            r.update({"ret_rule": float(np.average(bs, weights=w_test)),
                      "exc_rule": exceed_rate(bs, be, y_t, delta, w_test)})
        if best["WR"] is not None:
            bs = rules_t[best["WR"]][0]
            r.update({"ret_same": float(np.average(bs, weights=w_test)),
                      "exc_same": exceed_rate(bs, med_t, y_t, delta, w_test)})
        rows.append(r)
        print(s, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    df = pd.DataFrame(rows)
    df["gain"] = df.ret_wr - df.ret_rule
    df["gain_same"] = df.ret_wr - df.ret_same
    df.to_csv(out / "splits.tsv", sep="\t", index=False)
    summ = {"n_splits": len(df), "gain_median": df.gain.median(), "gain_q025": df.gain.quantile(0.025),
            "gain_q975": df.gain.quantile(0.975), "gain_pos_share": float((df.gain > 0).mean()),
            "gain_same_median": df.gain_same.median(), "gain_same_q025": df.gain_same.quantile(0.025),
            "gain_same_q975": df.gain_same.quantile(0.975),
            "ret_wr_median": df.ret_wr.median(), "ret_rule_median": df.ret_rule.median(),
            "exc_wr_median": df.exc_wr.median(), "exc_wr_max": df.exc_wr.max(),
            "exc_wr_over_alpha_share": float((df.exc_wr > alpha).mean()),
            "exc_rule_over_alpha_share": float((df.exc_rule > alpha).mean()),
            "n_distinct_rules": int(df.best_rule.nunique())}
    write_json(summ, out / "summary.json")
    print(summ)
    write_provenance(f"{STAGE}/dev{a.dev}", cfg, [proc / "preds"], [out / "splits.tsv"])


if __name__ == "__main__":
    main()
