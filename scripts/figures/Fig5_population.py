"""Figure 5. Imputing every participant gives accurate national estimates, selecting by reliability biases them, and
hip-worn devices need local recalibration."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import panels_population as P  # noqa: E402
from figstyle import panel, save  # noqa: E402

s = P.semisynthetic()
fig = plt.figure(figsize=(7.2, 9.2))
gs = fig.add_gridspec(3, 1, hspace=0.45, top=0.97, bottom=0.06, left=0.2, right=0.98, height_ratios=[1.35, 1, 0.8])
top = gs[0].subgridspec(1, 3, wspace=0.08)
src = {"semisynthetic": s}
TK = [-3000, -1000, -300, -100, 0, 100, 300, 1000, 3000]
TL = ["−3k", "", "−300", "", "0", "", "300", "", "3k"]
for j, (est, what, lab, letter) in enumerate([("gap_income", "bias", "Bias of income gap, steps/day", "a"),
                                             ("gap_income", "coverage", "Coverage of 95% CI for income gap, %", "b"),
                                             ("mean", "bias", "Bias of mean daily steps, steps/day", "c")]):
    ax = fig.add_subplot(top[j])
    im, df = P.heatmap(ax, s, est, what, labels=j == 0)
    if what == "coverage":
        P.colorbar(ax, im, lab, [0, 50, 95], ["0", "50", "95"])
    else:
        P.colorbar(ax, im, lab, TK, TL)
    src[f"heat_{est}_{what}"] = df.reset_index(names="approach")
    panel(ax, letter)

mid = gs[1].subgridspec(1, 2, wspace=0.62, width_ratios=[1, 1])
ax = fig.add_subplot(mid[0])
src["selection"] = P.selection_bars(ax, s)
pos = ax.get_position()
ax.set_position([pos.x0 - 0.08, pos.y0, pos.width + 0.08, pos.height])
panel(ax, "d")
ax = fig.add_subplot(mid[1])
src["national"] = P.national(ax, "gap_income", "Income gap, steps/day (NHANES 2011–2014)")
panel(ax, "e")

bot = gs[2].subgridspec(1, 2, wspace=0.42)
ax = fig.add_subplot(bot[0])
src["hip_error"] = P.hip_error(ax)
pos = ax.get_position()
ax.set_position([pos.x0 - 0.08, pos.y0, pos.width + 0.06, pos.height])
panel(ax, "f")
ax = fig.add_subplot(bot[1])
src["hip_retention"] = P.hip_retention(ax)
panel(ax, "g")
save(fig, "Fig5_population", src, col_tol=0.03, overlap_cols=False)
