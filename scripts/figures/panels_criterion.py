"""Panels on the reliability criterion and on what the score responds to. Each function draws into the axes it is
given and returns the table it plotted, so main and supplementary figures share one implementation."""
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figstyle import C, RES

R = RES / "09_reliability"
RI = RES / "18_interpret/dev7"


def _ts(k):
    return pd.read_csv(R / f"{k}/test_summary.tsv", sep="\t")


def risk_coverage(ax):
    rc = pd.read_csv(R / "dev7/risk_coverage.tsv", sep="\t")
    lab = {"WR reliability": ("WearRecover", C["wr"], "-"), "GBM reliability": ("Gradient-boosted", C["gbm"], "-"),
           "Wear time (E2)": ("Wear time, imputed", C["rule2"], "--"),
           "Wear time (VD600)": ("Wear time, valid-day", C["rule"], "--")}
    d = rc[rc.outcome == "steps"]
    for k, (l, c, ls) in lab.items():
        q = d[d.ranking == k]
        ax.plot(100 * q.coverage, 100 * q.risk, color=c, ls=ls, label=l)
    ax.axhline(10, color=C["grey"], lw=0.6, ls=":")
    ax.set_xlabel("Participants retained, %")
    ax.set_ylabel("Error > 500 steps/day, %")
    ax.set_xlim(5, 100)
    ax.set_ylim(0, 27)
    ax.legend(loc="upper left", fontsize=6.0, handlelength=1.6)
    return d


APPROACH = [("WR", "WearRecover criterion", C["wr"]), ("GBM", "Gradient-boosted criterion", C["gbm"]),
            ("WR + best", "Best rule, WearRecover estimate", C["wr"]),
            ("GBM + best", "Best rule, gradient-boosted estimate", C["gbm"]),
            ("Best wear-time rule", "Best wear-time rule", C["rule2"]),
            ("Best valid-day rule", "Best valid-day rule", C["rule"]),
            ("R2 ", "UK Biobank rule", C["ukb"]), ("R3 ", "22.8 h on 3 days", C["grey"]),
            ("R1 ", "10 h on 4 days", C["grey"])]


def _row(t, key):
    q = t[(t.setting == "steps_d500_a0.1") & t.method.str.startswith(key.strip()) &
          ~t.method.str.startswith("Best imputation")]
    if key in ("WR", "GBM"):
        q = q[q.method == key]
    return q.iloc[0] if len(q) else None


def retention_table(ax_ret, ax_exc):
    """Retention (bars) and error rate among the retained (points with 95% CI) of each approach, for both test
    directions; approaches above the 10% target are drawn hatched."""
    rows = []
    for cyc, k in [("2013–2014 test", "dev7"), ("2011–2012 test", "dev8")]:
        t = _ts(k)
        for key, lab, c in APPROACH:
            r = _row(t, key)
            if r is not None:
                rows.append({"test": cyc, "approach": lab, "rule": re.sub(r".*\((.*)\)$", r"\1", r.method),
                             "retention": 100 * r.retention, "exceed": 100 * r.exceed,
                             "exceed_lo": 100 * r.exceed_lo, "exceed_hi": 100 * r.exceed_hi})
    df = pd.DataFrame(rows)
    y = np.arange(len(APPROACH))
    for j, (cyc, h, alpha) in enumerate([("2013–2014 test", -0.19, 1.0), ("2011–2012 test", 0.19, 0.45)]):
        for i, (key, lab, c) in enumerate(APPROACH):
            r = df[(df.test == cyc) & (df.approach == lab)].iloc[0]
            miss = r.exceed > 10
            ax_ret.barh(i + h, r.retention, 0.36, color="white" if miss else c, alpha=1 if miss else alpha,
                        edgecolor=c, hatch="////" if miss else None, lw=0.6)
            ax_exc.errorbar(r.exceed, i + h, xerr=[[r.exceed - r.exceed_lo], [r.exceed_hi - r.exceed]], fmt="o",
                            ms=2.8, color=c, alpha=alpha if alpha < 1 else 1, elinewidth=0.6,
                            mfc="white" if j else c, mew=0.7)
    ax_ret.set_yticks(y, [lab for _, lab, _ in APPROACH], fontsize=6.3)
    ax_ret.set_ylim(len(APPROACH) - 0.45, -0.55)
    ax_ret.set_xlim(0, 100)
    ax_ret.set_xlabel("Participants retained, %")
    ax_exc.axvspan(0, 10, color=C["ok"], alpha=0.10, lw=0)
    ax_exc.axvline(10, color=C["grey"], lw=0.6, ls=":")
    ax_exc.set_yticks(y, [])
    ax_exc.set_ylim(len(APPROACH) - 0.45, -0.55)
    ax_exc.set_xlim(0, 32)
    ax_exc.set_xlabel("Retained with error\n> 500 steps/day, %")
    from matplotlib.patches import Patch
    ax_ret.legend([Patch(color=C["dark"]), Patch(color=C["dark"], alpha=0.45),
                   Patch(facecolor="white", edgecolor=C["dark"], hatch="////", lw=0.6)],
                  ["2013–2014 test", "2011–2012 test", "Misses 10% target"], loc="lower left",
                  bbox_to_anchor=(0, 1.0), ncol=3, fontsize=5.9, handlelength=1.2, columnspacing=0.8,
                  borderaxespad=0.2)
    return df


SLAB = {"steps_d500_a0.1": "500 steps/day, 10%", "steps_d1000_a0.1": "1,000 steps/day, 10%",
        "steps_d1500_a0.1": "1,500 steps/day, 10%", "steps_d500_a0.05": "500 steps/day, 5%",
        "cadence_d5_a0.1": "Cadence 5/min, 10%"}


def gain_heatmap(ax):
    """Retention gain of the WearRecover criterion over the best wear-time rule, by setting and test."""
    cols = [("dev7", "2013–2014\ntest"), ("dev8", "2011–2012\ntest"), ("dev7_M7", "Consumer-\ngrade wear")]
    rows = []
    for k, lab in cols:
        t = _ts(k)
        for s_ in SLAB:
            q = t[(t.setting == s_) & (t.method == "WR")]
            v = 100 * q.minus_best_rule.iloc[0] if len(q) and pd.notna(q.minus_best_rule.iloc[0]) else np.nan
            ret = 100 * q.retention.iloc[0] if len(q) else np.nan
            rows.append({"test": lab.replace("\n", " "), "setting": SLAB[s_], "gain": v, "retention_wr": ret})
    df = pd.DataFrame(rows)
    m = df.pivot(index="setting", columns="test", values="gain").loc[list(SLAB.values()),
                                                                     [c.replace("\n", " ") for _, c in cols]]
    r = df.pivot(index="setting", columns="test", values="retention_wr").loc[m.index, m.columns]
    im = ax.imshow(m.values, cmap="Reds", vmin=0, vmax=30, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            if np.isnan(v):
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color=C["light"], lw=0))
                ax.text(j, i, f"no rule\n({r.values[i, j]:.0f}% vs 0)", ha="center", va="center", fontsize=5.2,
                        color=C["dark"])
            else:
                ax.text(j, i, f"+{v:.1f}", ha="center", va="center", fontsize=6.3,
                        color="white" if v > 18 else C["dark"])
    ax.set_xticks(range(len(cols)), [c for _, c in cols], fontsize=6.2)
    ax.set_yticks(range(len(SLAB)), list(SLAB.values()), fontsize=6.2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("Gain over best rule,\npercentage points", fontsize=6.2)
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_linewidth(0.4)
    return df


SHORT = {"exp_steps_missed": "Expected share of steps missed", "obs_rate": "Observed step rate",
         "frac_missing": "Fraction of week unobserved", "miss_share_night": "Missing time at night",
         "age": "Age", "longest_gap_h": "Longest gap", "day_cv": "Day-to-day variation",
         "miss_share_day": "Missing time in daytime", "bmi": "Body mass index", "female": "Sex",
         "n_days_lt1h": "Days with <1 h observed"}


def importance(ax, n=6):
    imp = pd.read_csv(RI / "shap_importance.tsv", sep="\t")
    pv = imp.pivot(index="feature", columns="target", values="share").sort_values("probability").iloc[-n:]
    yy = np.arange(len(pv))
    ax.barh(yy + 0.2, 100 * pv.probability, 0.38, color=C["wr"], label="Reliability score")
    ax.barh(yy - 0.2, 100 * pv.error, 0.38, color=C["grey"], label="Actual error")
    ax.set_yticks(yy, [SHORT[f] for f in pv.index], fontsize=6.2)
    ax.set_xlabel("Share of explained variation, %")
    ax.legend(fontsize=6, loc="lower right", handlelength=1)
    return imp


def equal_wear(ax):
    eq = pd.read_csv(RI / "equal_wear.tsv", sep="\t")
    order = [("10-20%", "Mostly night"), ("10-20%", "Mostly daytime"), ("10-20%", "Whole days"),
             (">=20%", "Mostly night"), (">=20%", "Mostly daytime"), (">=20%", "Whole days")]
    labs = []
    for i, (wb, wh) in enumerate(order):
        r = eq[(eq.wear_bin == wb) & (eq["where"] == wh)]
        if r.empty:
            continue
        r = r.iloc[0]
        ax.plot([100 * r.retained_rule, 100 * r.retained_wr], [-i, -i], color=C["light"], lw=2, zorder=1)
        ax.scatter(100 * r.retained_rule, -i, s=14, color=C["rule2"], marker="s", zorder=2,
                   label="Best wear-time rule" if i == 0 else None)
        ax.scatter(100 * r.retained_wr, -i, s=14, color=C["wr"], zorder=3,
                   label="WearRecover criterion" if i == 0 else None)
        labs.append((-i, f"{wh}, {wb.replace('>=', '≥').replace('-', '–')}"))
    ax.set_yticks([a for a, _ in labs], [b for _, b in labs], fontsize=6.2)
    ax.set_xlim(-5, 105)
    ax.set_xlabel("Weeks retained, %")
    ax.legend(fontsize=5.9, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handletextpad=0.2,
              columnspacing=0.6, borderaxespad=0.2)
    return eq


def activity_quintile(ax):
    who = pd.read_csv(RI / "who_retained.tsv", sep="\t")
    for var, mth, col, ls, lab in [("true_steps", "retained_wr", C["wr"], "-", "Criterion, by mean steps"),
                                   ("true_steps", "retained_rule", C["rule2"], "-", "Best rule, by mean steps"),
                                   ("true_cv", "retained_wr", C["wr"], ":", "Criterion, by day-to-day variation")]:
        z = who[who.variable == var]
        ax.plot(range(1, 6), 100 * z[mth], "o", ls=ls, ms=2.5, color=col, label=lab)
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("Fifth of participants (lowest to highest)")
    ax.set_ylabel("Weeks retained, %")
    ax.set_ylim(55, 100)
    ax.legend(fontsize=5.8, loc="lower left", handlelength=1.4)
    return who
