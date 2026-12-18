"""Supplementary Figure S4. Distribution of income-gap estimates across semi-synthetic replicates."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from figstyle import C, RES, panel, save  # noqa: E402

SCEN = [("empirical", "Real wear patterns"), ("income", "Less wear in lower-income adults"),
        ("activity", "Less wear in less active adults"), ("consumer", "Consumer-grade wear"),
        ("unseen", "Heavier wear loss, beyond the training range"), ("active", "Device off during the most active hours")]
APP = [("P1", "22.8-h rule"), ("P2", "10-h rule"), ("P3", "10-h rule, weighted"), ("P4", "UK Biobank rule"),
       ("P5", "Hot-deck imputation"), ("P6", "WearRecover imputation"), ("P7", "WearRecover-retained")]
reps = pd.concat(pd.read_csv(RES / f"11_semisynthetic/reps_{k}.tsv", sep="\t") for k, _ in SCEN)
g = reps[reps.estimand == "gap_income"]
fig, axes = plt.subplots(3, 2, figsize=(7.2, 7.8), sharey=True, gridspec_kw={"wspace": 0.08, "hspace": 0.6})
for ax, (k, lab), letter in zip(axes.ravel(), SCEN, "abcdef"):
    z = g[g.scenario == k]
    data = [z[z.method == m].est.values for m, _ in APP]
    bp = ax.boxplot(data, vert=False, widths=0.6, patch_artist=True, showfliers=False,
                    medianprops={"color": "black", "lw": 0.8}, whiskerprops={"lw": 0.6}, capprops={"lw": 0.6})
    for patch, (m, _) in zip(bp["boxes"], APP):
        patch.set_facecolor(C["wr"] if m in ("P6", "P7") else C["rule2"])
        patch.set_alpha(0.6)
        patch.set_linewidth(0.6)
    ax.axvline(z.truth.iloc[0], color=C["dark"], lw=0.7, ls="--")
    ax.set_yticks(range(1, len(APP) + 1), [l for _, l in APP])
    ax.set_title(lab, fontsize=7.2)
    ax.set_xlabel("Income gap estimate, steps/day")
    panel(ax, letter)
axes[0, 0].invert_yaxis()  # y is shared: invert once
save(fig, "FigS4_semisynthetic", {"replicates": g})
