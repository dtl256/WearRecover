"""Panels on national estimates (semi-synthetic population and NHANES 2011–2014) and on hip-worn devices."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import SymLogNorm
from figstyle import C, RES

SCEN = [("empirical", "Real wear\npatterns"), ("income", "Less wear,\nlower income"),
        ("activity", "Less wear,\nless active"), ("consumer", "Consumer-\ngrade wear"),
        ("unseen", "Beyond\ntraining range"), ("active", "Off during\nactive hours")]
APP = [("P1", "22.8-h rule"), ("P2", "10-h rule"), ("P3", "10-h rule, weighted"), ("P4", "UK Biobank rule"),
       ("P5", "Hot-deck imputation"), ("P6", "WearRecover imputation"), ("P6g", "Gradient-boosted imputation"),
       ("P7", "WearRecover-retained only"), ("P7g", "Gradient-boosted-retained only")]
APP_R = [("P1", "22.8-h rule"), ("P2", "10-h rule"), ("P3", "10-h rule, weighted"), ("P4", "UK Biobank rule"),
         ("P5", "Hot-deck imputation"), ("P6", "WearRecover imputation"), ("P6g", "Gradient-boosted imputation"),
         ("P6a", "WearRecover imputation,\navailability weights"), ("P7", "WearRecover-retained only")]
D = [500, 1000, 1500, 2000, 3000]


def semisynthetic():
    return pd.concat(pd.read_csv(RES / f"11_semisynthetic/summary_{k}.tsv", sep="\t") for k, _ in SCEN)


def _fmt(v):
    if abs(v) >= 999.5:
        return f"{v / 1000:.1f}k".replace("-", "−")
    return f"{v:.0f}".replace("-", "−")


def heatmap(ax, s, estimand, what, labels=True):
    """Methods (rows) by missingness scenario (columns); bias on a diverging symmetric-log scale, coverage on a
    sequential scale."""
    m = np.array([[s[(s.scenario == k) & (s.estimand == estimand) & (s.method == a)][what].iloc[0]
                   for k, _ in SCEN] for a, _ in APP])
    if what == "coverage":
        m = 100 * m
        im = ax.imshow(m, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        txt = [[f"{v:.0f}" for v in r] for r in m]
        dark = m > 60
    else:
        im = ax.imshow(m, cmap="RdBu_r", norm=SymLogNorm(linthresh=100, linscale=0.6, vmin=-4000, vmax=4000),
                       aspect="auto")
        txt = [[_fmt(v) for v in r] for r in m]
        dark = np.abs(m) > 900
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=5.3,
                    color="white" if dark[i, j] else C["dark"])
    for y in (4.5, 6.5):
        ax.axhline(y, color="white", lw=1.5)
    ax.set_xticks(range(len(SCEN)), [l for _, l in SCEN], fontsize=5.4, rotation=90)
    ax.set_yticks(range(len(APP)), [l for _, l in APP] if labels else [], fontsize=6.2)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im, pd.DataFrame(m, index=[l for _, l in APP], columns=[l.replace("\n", " ") for _, l in SCEN])


def colorbar(ax, im, label, ticks=None, labels=None):
    cb = ax.figure.colorbar(im, ax=ax, orientation="horizontal", fraction=0.045, pad=0.24, aspect=22)
    if ticks is not None:
        cb.set_ticks(ticks, labels=labels)
    cb.set_label(label, fontsize=6.0)
    cb.ax.tick_params(labelsize=5.6, length=1.5)
    cb.outline.set_linewidth(0.4)
    cb.ax.minorticks_off()


def selection_bars(ax, s):
    """Bias of the income gap among adults retained by a criterion (outlined bar) and the part due to whom was
    selected (filled bar: the same adults and weights with their complete-week values)."""
    rows = []
    x = np.arange(len(SCEN))
    for j, (m, c, lab) in enumerate([("P7", C["wr"], "WearRecover-retained"), ("P7g", C["gbm"], "Gradient-boosted-retained")]):
        tot = [s[(s.scenario == k) & (s.estimand == "gap_income") & (s.method == m)].bias.iloc[0] for k, _ in SCEN]
        sel = [s[(s.scenario == k) & (s.estimand == "gap_income") & (s.method == f"{m}|true")].bias.iloc[0]
               for k, _ in SCEN]
        ax.bar(x + (2 * j - 1.5) * 0.2, tot, 0.19, facecolor="white", edgecolor=c, lw=0.9, label=f"{lab}: estimate")
        ax.bar(x + (2 * j - 0.5) * 0.2, sel, 0.19, color=c, label=f"{lab}: due to selection")
        rows += [{"scenario": k, "approach": lab, "bias": t, "selection_bias": v} for (k, _), t, v in zip(SCEN, tot, sel)]
    ax.axhline(0, color=C["dark"], lw=0.6)
    ax.set_xticks(x, [l for _, l in SCEN], fontsize=5.6, rotation=90)
    ax.set_ylabel("Bias of income gap, steps/day")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}".replace("-", "−")))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=5.6, handlelength=1.2, ncol=2, columnspacing=0.8,
              borderaxespad=0.2)
    return pd.DataFrame(rows)


def national(ax, estimand, xlabel, labels=True):
    ne = pd.read_csv(RES / "10_real_population/national_estimates.tsv", sep="\t")
    q = ne[ne.estimand == estimand].set_index("method")
    for i, (m, _) in enumerate(APP_R):
        r = q.loc[m]
        c = C["wr"] if m in ("P6", "P6a", "P7") else (C["gbm"] if m == "P6g" else C["rule"])
        ax.errorbar(r.est, i, xerr=[[r.est - r.lo], [r.hi - r.est]], fmt="o", ms=3.5, color=c, elinewidth=0.8)
    ax.set_yticks(range(len(APP_R)), [l for _, l in APP_R] if labels else [], fontsize=6.2)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    return ne


def analysed_share(ax, labels=True):
    sh = pd.read_csv(RES / "10_real_population/analysed_share.tsv", sep="\t")
    z = sh.pivot(index="approach", columns="pir_group", values="pct_analysed")
    alias = {"P3": "P2", "P5": "P6", "P6g": "P6", "P6a": "P6"}  # same participants analysed
    for i, (m, _) in enumerate(APP_R):
        r = z.loc[alias.get(m, m)]
        ax.plot([r["<=1.3"], r[">=3.5"]], [i, i], color=C["light"], lw=2, zorder=1)
        ax.scatter(r["<=1.3"], i, color=C["wr"], s=14, zorder=2, label="PIR ≤1.3" if i == 0 else None)
        ax.scatter(r[">=3.5"], i, color=C["rule"], s=14, zorder=2, label="PIR ≥3.5" if i == 0 else None)
    ax.set_yticks(range(len(APP_R)), [l for _, l in APP_R] if labels else [], fontsize=6.2)
    ax.invert_yaxis()
    ax.set_xlabel("Adults analysed, %")
    ax.set_xlim(80, 101)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=6.0, handletextpad=0.1, borderaxespad=0.3)
    return sh


def hip_error(ax):
    sw = pd.read_csv(RES / "13_external_eval/external_delta_sweep.tsv", sep="\t")
    xs = np.arange(len(D))
    for m, c, lab in [("WR", C["wr"], "WearRecover"), ("GBM", C["gbm"], "Gradient-boosted")]:
        for how, ls, mk in [("carried over", "--", "o"), ("recalibrated", "-", "s")]:
            q = sw[(sw.method == m) & (sw.calibration == how) & (sw.retention > 0)].set_index("delta")
            ax.plot([xs[D.index(d)] for d in q.index], 100 * q.exceed, ls=ls, marker=mk, ms=3.5, color=c,
                    label=f"{lab}, {'carried over' if how == 'carried over' else 'local'}")
    ax.axhline(10, color=C["grey"], lw=0.6, ls=":")
    ax.set_xticks(xs, [f"{d:,}" for d in D])
    ax.set_xlabel("Tolerance, steps/day")
    ax.set_ylabel("Retained with error\nabove tolerance, %")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right", ncol=1, fontsize=5.8, handlelength=1.8)
    return sw


def hip_retention(ax):
    sw = pd.read_csv(RES / "13_external_eval/external_delta_sweep.tsv", sep="\t")
    xs = np.arange(len(D))
    rows = []
    w = 0.26
    for j, (m, c, lab) in enumerate([("WR", C["wr"], "WearRecover"), ("GBM", C["gbm"], "Gradient-boosted"),
                                     ("Best", C["rule2"], "Best wear-time rule")]):
        vals = []
        for d in D:
            q = (sw[sw.method.str.startswith("Best") & (sw.delta == d)] if m == "Best"
                 else sw[(sw.method == m) & (sw.calibration == "recalibrated") & (sw.delta == d)])
            vals.append(100 * q.retention.iloc[0] if len(q) else 0.0)
            rows.append({"method": lab, "delta": d, "retention": vals[-1]})
        ax.bar(xs + (j - 1) * w, vals, w, color=c, label=lab)
        for xx, vv in zip(xs + (j - 1) * w, vals):
            if vv == 0:
                ax.text(xx, 1.5, "0", ha="center", va="bottom", fontsize=5.6, color=c)
    ax.set_xticks(xs, [f"{d:,}" for d in D])
    ax.set_xlabel("Tolerance, steps/day")
    ax.set_ylabel("Retained after local\ncalibration, %")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper left", ncol=1, fontsize=5.8, handlelength=1.2)
    return pd.DataFrame(rows)
