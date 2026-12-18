"""Supplementary Figures S1-S3 and S5 (S4 is drawn by FigS4_semisynthetic.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from figstyle import C, RES, STRUCT_COL, STRUCT_LAB, panel, save  # noqa: E402


def s1():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.35})
    src = []
    for ax, d, lab in [(axes[0], "dev7", "Developed on 2011–2012"), (axes[1], "dev8", "Developed on 2013–2014")]:
        t = pd.read_csv(RES / f"07_train/training_log_{d}.tsv", sep="\t")
        ax.plot(t.epoch + 1, t.train_loss, color=C["grey"], label="Training")
        ax.plot(t.epoch + 1, t.val_loss, color=C["wr"], label="Validation")
        b = t.val_loss.idxmin()
        ax.scatter(t.epoch[b] + 1, t.val_loss[b], color=C["wr"], s=14, zorder=3)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Pinball loss")
        ax.set_title(lab, fontsize=7.2)
        ax.set_ylim(0, 0.8)
        ax.legend(loc="upper right")
        src.append(t.assign(development=d))
    panel(axes[0], "a")
    panel(axes[1], "b")
    save(fig, "FigS1_training", {"training": pd.concat(src)})


def s2():
    tp = pd.read_csv(RES / "09_reliability/dev7/threshold_paths.tsv", sep="\t")
    rf = pd.read_csv(RES / "09_reliability/dev7/rule_family_calibration.tsv", sep="\t")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.35})
    ax = axes[0]
    q = tp[tp.setting == "steps_d500_a0.1"]
    for m, c, lab in [("WR", C["wr"], "WearRecover"), ("GBM", C["gbm"], "Gradient-boosted")]:
        z = q[q.model == m]
        ax.plot(100 * z.retention, 100 * z.ub, color=c, label=f"{lab}, upper bound")
        ax.plot(100 * z.retention, 100 * z.exceed, color=c, ls="--", lw=0.9, label=f"{lab}, estimate")
    ax.axhline(10, color=C["grey"], lw=0.6, ls=":")
    ax.set_xlabel("Threshold-testing participants retained, %")
    ax.set_ylabel("Error > 500 steps/day, %")
    ax.set_ylim(0, 16)
    ax.legend(loc="upper left", fontsize=5.8)
    panel(ax, "a")
    ax = axes[1]
    z = rf[(rf.setting == "steps_d500_a0.1") & (rf.estimator == "own")].copy()
    z["family"] = np.where(z.rule.str.startswith("imputed") | z.rule.isin(["UKB+E2", "any+E2"]), "Imputation",
                           "Valid-day mean")
    for f, c in [("Valid-day mean", C["rule"]), ("Imputation", C["rule2"])]:
        zz = z[z.family == f]
        ok = zz.ub <= 0.10
        ax.scatter(100 * zz.ub[~ok], 100 * zz.retention[~ok], s=5, color=c, alpha=0.35, lw=0)
        ax.scatter(100 * zz.ub[ok], 100 * zz.retention[ok], s=9, color=c, lw=0, label=f"{f} rules")
    wr = q[q.model == "WR"]
    sel = wr[wr.ub <= 0.10].iloc[-1]
    ax.scatter(100 * sel.ub, 100 * sel.retention, s=30, color=C["wr"], marker="*", zorder=4,
               label="WearRecover threshold")
    ax.axvline(10, color=C["grey"], lw=0.6, ls=":")
    ax.set_xlabel("Upper bound of error > 500 steps/day, %")
    ax.set_ylabel("Threshold-testing participants\nretained, %")
    ax.set_xlim(0, 40)
    ax.legend(loc="lower right", fontsize=5.8)
    panel(ax, "b")
    save(fig, "FigS2_selection", {"threshold_paths": q, "rule_candidates": z})


def s3():
    t = pd.read_csv(RES / "15_tables/estimator_by_mask_all.tsv", sep="\t")
    t = t[t.set.str.match(r"h1_M[1-4,6]_\d\d")].copy()
    t["pattern"] = t.set.str[3:5]
    t["fraction"] = t.set.str[-2:].astype(int)
    ests = [("E1", "Scaled by wear time"), ("VD600", "Valid-day mean, 10 h"), ("E2", "Same-time-of-day mean"),
            ("E4", "Shrinkage to population"), ("E5", "Nearest-neighbour hot-deck"), ("WR", "WearRecover")]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.9), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.12, "hspace": 0.35, "top": 0.86})
    for ax, (e, lab), letter in zip(axes.ravel(), ests, "abcdef"):
        for s in ["M1", "M2", "M3", "M4", "M6"]:
            z = t[(t.estimator == e) & (t.pattern == s)].sort_values("fraction")
            ax.plot(z.fraction, z.mae_steps, marker="o", ms=2.5, color=STRUCT_COL[s],
                    label=STRUCT_LAB[s].replace("1-12", "1–12"))
        ax.set_title(lab, fontsize=7.2)
        ax.set_yscale("log")
        ax.set_ylim(20, 12000)
        panel(ax, letter)
    for ax in axes[1]:
        ax.set_xlabel("Minutes unobserved, %")
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean absolute error, steps/day")
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=5, fontsize=6.2, columnspacing=1.0)
    for ax in axes[:, 1:].ravel():
        ax.tick_params(labelleft=False)
    save(fig, "FigS3_error_by_fraction", {"estimator_by_fraction": t})


def s5():
    t = pd.read_csv(RES / "10_real_population/mnar_sensitivity.tsv", sep="\t")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.35})
    for ax, est, lab, letter in [(axes[0], "mean", "Mean daily steps", "a"),
                                 (axes[1], "gap_income", "Income gap, steps/day", "b")]:
        for sc, c, l in [("all", C["wr"], "All participants"), ("low_income_only", C["ukb"], "Lower-income only")]:
            z = t[(t.scope == sc) & (t.estimand == est)]
            ax.plot(z.k, z.est, marker="o", ms=3, color=c, label=l)
            ax.fill_between(z.k, z.lo, z.hi, color=c, alpha=0.15, lw=0)
        ax.axvline(1, color=C["grey"], lw=0.6, ls=":")
        ax.set_xlim(0.45, 1.55)
        ax.set_xticks([0.5, 0.75, 1.0, 1.25, 1.5])
        ax.set_xlabel("Steps in unobserved minutes relative to prediction")
        ax.set_ylabel(lab)
        ax.legend(loc="upper left" if est == "mean" else "upper right", fontsize=6)
        panel(ax, letter)
    save(fig, "FigS5_unobserved_steps", {"sensitivity": t})


if __name__ == "__main__":
    for f in (s1, s2, s3, s5):
        f()
