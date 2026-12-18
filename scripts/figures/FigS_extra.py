"""Supplementary figures with the panels that support Figures 4 and 5: calibration and subgroups of the criterion,
what the score responds to, the population analyses in detail, and hip-device and definition checks."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import panels_extra as E  # noqa: E402
import panels_population as P  # noqa: E402
from figstyle import C, panel, save  # noqa: E402

# criterion: calibration and subgroups
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.75})
src = {"calibration": E.calibration(ax[0]), "subgroup": E.subgroup(ax[1])}
panel(ax[0], "a")
panel(ax[1], "b")
save(fig, "FigS_criterion_extra", src)

# what the score responds to
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw={"wspace": 1.25})
src = {"dependence": E.dependence(ax[0]), "occlusion": E.occlusion(ax[1]), "income_shift": E.income_shift(ax[2])}
for a, l in zip(ax, "abc"):
    panel(a, l)
save(fig, "FigS_interpret_extra", src)

# population analyses in detail
s = P.semisynthetic()
SEL = [("P1", "22.8-h rule"), ("P2", "10-h rule"), ("P3", "10-h rule, weighted"), ("P4", "UK Biobank rule"),
       ("P7", "WearRecover-retained only"), ("P7g", "Gradient-boosted-retained only")]
COL = [C["grey"], C["ukb"], C["ok"], C["gbm"], C["dark"], C["rule2"]]
fig = plt.figure(figsize=(7.2, 3.6))
gs = fig.add_gridspec(1, 3, wspace=0.12, left=0.2, right=0.98, top=0.8, bottom=0.2)
ax = fig.add_subplot(gs[0])
off = np.linspace(-0.27, 0.27, len(P.SCEN))
y = np.arange(len(SEL))
rows = []
for j, ((k, lab), c) in enumerate(zip(P.SCEN, COL)):
    q = s[(s.scenario == k) & (s.estimand == "mean")].set_index("method")
    ax.scatter([q.loc[m].bias for m, _ in SEL], y + off[j], s=12, color=c, zorder=3, label=lab.replace("-\n", "-").replace("\n", " "))
    ax.scatter([q.loc[f"{m}|true"].bias for m, _ in SEL], y + off[j], s=12, facecolor="white", edgecolor=c, lw=0.8,
               zorder=3)
    rows += [{"scenario": k, "approach": l, "bias": q.loc[m].bias, "selection_bias": q.loc[f"{m}|true"].bias}
             for m, l in SEL]
ax.axvline(0, color=C["dark"], lw=0.6)
ax.set_xscale("symlog", linthresh=100, linscale=0.6)
ax.set_xlim(-5000, 5000)
ax.set_xticks([-3000, -300, 0, 300, 3000], ["−3,000", "−300", "0", "300", "3,000"])
ax.xaxis.set_minor_locator(plt.NullLocator())
ax.set_yticks(y, [l for _, l in SEL], fontsize=6.2)
ax.invert_yaxis()
ax.set_xlabel("Bias of mean daily steps,\nsteps/day (symmetric log)")
ax.legend(loc="lower left", bbox_to_anchor=(-0.9, 1.02), ncol=3, fontsize=5.8, handletextpad=0.1, columnspacing=0.8)
panel(ax, "a")
pos = ax.get_position()
ax.set_position([pos.x0, pos.y0, pos.width * 0.9, pos.height])
ax = fig.add_subplot(gs[1])
ne = P.national(ax, "mean", "Mean daily steps\n(NHANES 2011–2014)")
ax.set_position([ax.get_position().x0 + 0.12, pos.y0, pos.width * 0.7, pos.height])
panel(ax, "b")
ax = fig.add_subplot(gs[2])
sh = P.analysed_share(ax, labels=False)
ax.set_position([ax.get_position().x0 + 0.06, pos.y0, pos.width * 0.8, pos.height])
panel(ax, "c")
save(fig, "FigS_population_extra", {"mean_selection": pd.DataFrame(rows), "national": ne, "analysed_share": sh},
     col_tol=0.03, overlap_cols=False)

# hip-worn devices and definitions
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"wspace": 0.75})
src = {"hip_bias": E.hip_bias(ax[0]), "sensitivity": E.sensitivity(ax[1])}
panel(ax[0], "a")
panel(ax[1], "b")
save(fig, "FigS_transfer_extra", src)
