"""Figure 3. When the device is off matters as much as how long: error by missingness structure."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from figstyle import RES, STRUCT_COL, STRUCT_LAB, panel, save  # noqa: E402

ex = pd.read_csv(RES / "04b_mask_examples/mask_examples.tsv", sep="\t")
h1 = pd.read_csv(RES / "06_h1_summary/h1_structure_contrast.tsv", sep="\t")
tab = pd.read_csv(RES / "15_tables/estimator_by_mask_all.tsv", sep="\t")
m6 = tab[tab.set.str.match(r"h1_M6_\d\d") & (tab.estimator == "E2")].copy()
m6["fraction_missing"] = m6.set.str[-2:].astype(int) / 100

fig = plt.figure(figsize=(7.2, 6.6))
gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.25], hspace=0.42)
top = gs[0].subgridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.32)
grid = top[0].subgridspec(3, 2, hspace=0.55, wspace=0.12)
order = [("h1_M1_20", "M1"), ("h1_M2_20", "M2"), ("h1_M3_20", "M3"), ("h1_M4_20", "M4"), ("h1_M6_20", "M6"),
         ("h1_M5", None)]
axes = []
for k, (name, s) in enumerate(order):
    ax = fig.add_subplot(grid[k // 2, k % 2])
    g = ex[ex["mask"] == name].pivot(index="day", columns="bin15", values="observed").values
    ax.imshow(g, aspect="auto", cmap="Greys_r", vmin=0, vmax=1, interpolation="nearest")
    ax.set_title((STRUCT_LAB[s] if s else "Real wear pattern").replace("1-12", "1–12"), fontsize=6.8, pad=2)
    ax.set_yticks([0, 6], ["1", "7"], fontsize=5.8)
    ax.set_xticks([0, 48, 95], ["0h", "12h", "24h"], fontsize=5.8)
    ax.tick_params(length=1.5, pad=1)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.4)
    axes.append(ax)
axes[0].set_ylabel("Day", fontsize=6.5, labelpad=1)
panel(axes[0], "a")

ax = fig.add_subplot(top[1])
d = h1[h1.estimator == "E2"]
for s in ["M1", "M2", "M3", "M4"]:
    ax.plot(100 * d.fraction_missing, 100 * d[f"within500_{s}"], marker="o", ms=3, color=STRUCT_COL[s], label=STRUCT_LAB[s].replace("1-12", "1–12"))
ax.plot(100 * m6.fraction_missing, 100 * m6.within500, marker="o", ms=3, color=STRUCT_COL["M6"], label=STRUCT_LAB["M6"])
ax.set_xlabel("Minutes unobserved, %")
ax.set_ylabel("Within 500 steps/day of complete week, %")
ax.set_ylim(-3, 103)
ax.set_xlim(0, 85)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, fontsize=6.2, handlelength=1.4, columnspacing=0.9,
          borderaxespad=0)
panel(ax, "b")

bot = gs[1].subgridspec(1, 2, wspace=0.08)
MASKS = [("h1_M5", "Real wear\npatterns"), ("h1_M7", "Consumer-\ngrade wear"), ("h1_M1_20", "Random\nminutes"),
         ("h1_M2_20", "Gaps of\n1–12 h"), ("h1_M3_20", "Same clock\nwindow"), ("h1_M4_20", "Whole\ndays"),
         ("h1_M6_20", "Off when\nactive")]
ESTS = [("E0", "Observed steps only"), ("E1", "Scaled by wear time"), ("VD600", "Valid-day mean, 10 h"),
        ("VD1368", "Valid-day mean, 22.8 h"), ("E2", "Same-time-of-day mean"), ("E4", "Shrinkage to population"),
        ("E5", "Nearest-neighbour hot-deck"), ("GBM", "Gradient-boosted quantiles"), ("WR", "WearRecover")]
src = []
for j, (col, lab, title, fmt) in enumerate([("within500", "steps", "Mean daily steps within 500 of truth, %", "{:.0f}"),
                                            ("within5_cadence", "cadence", "Peak 30-min cadence within 5 steps/min, %", "{:.0f}")]):
    ax = fig.add_subplot(bot[j])
    M = np.full((len(ESTS), len(MASKS)), np.nan)
    for i, (e, _) in enumerate(ESTS):
        for k, (s, _) in enumerate(MASKS):
            q = tab[(tab.set == s) & (tab.estimator == e)]
            if len(q):
                M[i, k] = 100 * q[col].iloc[0]
                src.append({"outcome": lab, "estimator": e, "mask": s, "pct_within": M[i, k]})
    ax.imshow(M, cmap="RdYlBu", vmin=0, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for k in range(M.shape[1]):
            if np.isfinite(M[i, k]):
                ax.text(k, i, fmt.format(M[i, k]), ha="center", va="center", fontsize=5.8,
                        color="white" if (M[i, k] < 22 or M[i, k] > 82) else "black")
    ax.set_xticks(range(len(MASKS)), [m[1].replace("-\n", "-").replace("\n", " ") for m in MASKS], fontsize=6.2, rotation=40,
                  ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(ESTS)), [e[1] for e in ESTS] if j == 0 else [], fontsize=6.3)
    ax.set_title(title, fontsize=7, pad=4)
    ax.tick_params(length=0)
    ax.axhline(6.5, color="black", lw=0.6)
    for sp in ax.spines.values():
        sp.set_visible(False)
    panel(ax, "c" if j == 0 else "d")
    for t in ax.texts:
        t._allow_overlap = True

save(fig, "Fig3_structure", {"mask_examples": ex, "structure_contrast": h1, "estimator_by_mask": pd.DataFrame(src)}, col_tol=0.2)
