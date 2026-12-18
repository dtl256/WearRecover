"""Figure 4. A calibrated criterion retains more participants at the same error target, because it judges a week by
the steps it is likely to have missed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import panels_criterion as P  # noqa: E402
from figstyle import panel, save  # noqa: E402

fig = plt.figure(figsize=(7.2, 8.6))
gs = fig.add_gridspec(3, 1, hspace=0.62, top=0.96, bottom=0.06, left=0.06, right=0.98, height_ratios=[1.15, 1, 1])
top = gs[0].subgridspec(1, 3, wspace=0.08, width_ratios=[1.0, 1.25, 0.75])
src = {}
ax = fig.add_subplot(top[0])
src["risk_coverage"] = P.risk_coverage(ax)
panel(ax, "a")
pos = ax.get_position()
ax.set_position([pos.x0 + 0.02, pos.y0, pos.width - 0.07, pos.height])
axb = fig.add_subplot(top[1])
axc = fig.add_subplot(top[2])
src["retention"] = P.retention_table(axb, axc)
b, c = axb.get_position(), axc.get_position()
axb.set_position([b.x0 + 0.13, b.y0, b.width - 0.10, b.height])
axc.set_position([c.x0 + 0.04, c.y0, c.width - 0.03, c.height])
panel(axb, "b")

mid = gs[1].subgridspec(1, 2, wspace=0.75, width_ratios=[1.1, 1])
ax = fig.add_subplot(mid[0])
src["gain"] = P.gain_heatmap(ax)
panel(ax, "c")
ax = fig.add_subplot(mid[1])
src["importance"] = P.importance(ax)
panel(ax, "d")

bot = gs[2].subgridspec(1, 2, wspace=0.55)
ax = fig.add_subplot(bot[0])
src["equal_wear"] = P.equal_wear(ax)
panel(ax, "e")
ax = fig.add_subplot(bot[1])
src["activity"] = P.activity_quintile(ax)
panel(ax, "f")
save(fig, "Fig4_criterion", src)
