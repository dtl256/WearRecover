"""Figure 2. Who wear-time rules remove, and when devices are off."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from figstyle import C, RES, panel, save  # noqa: E402

RULE_LAB = {"R1": "10 h on 4 days", "R2": "UK Biobank rule", "R3": "22.8 h on 3 days"}
RULE_COL = {"R1": C["rule"], "R2": C["ukb"], "R3": C["wr"]}
VAR_LAB = {"age_group": "Age, years", "female": "Sex", "race": "Race and ethnicity", "pir_group": "Income-to-poverty ratio",
           "education": "Education", "bmi_group": "BMI, kg/m²", "health": "Self-rated health"}
LEV_LAB = {"0": "Men", "1": "Women", "<=1.3": "≤1.3", ">=3.5": "≥3.5", "1.3-3.5": "1.3–3.5", "<HS": "Below high school",
           "HS": "High school", "College+": "College graduate", "<25": "<25", "25-30": "25–30", ">=30": "≥30",
           "20-39": "20–39", "40-59": "40–59", "60+": "≥60", "NH White": "Non-Hispanic White",
           "NH Black": "Non-Hispanic Black", "NH Asian": "Non-Hispanic Asian"}
ORDER = {"age_group": ["20-39", "40-59", "60+"], "female": ["0", "1"],
         "race": ["Mexican American", "Other Hispanic", "NH White", "NH Black", "NH Asian", "Other/multiracial"],
         "pir_group": ["<=1.3", "1.3-3.5", ">=3.5"], "education": ["<HS", "HS", "Some college", "College+"],
         "bmi_group": ["<25", "25-30", ">=30"], "health": ["Excellent/very good", "Good", "Fair/poor"]}

casc = pd.read_csv(RES / "02_cascade_rules/cascade.tsv", sep="\t")
exc = pd.read_csv(RES / "02_cascade_rules/exclusion_by_subgroup.tsv", sep="\t")
hd = pd.read_csv(RES / "02_cascade_rules/unobserved_by_hour_day.tsv", sep="\t")
exc["level"] = exc.level.astype(str)

fig = plt.figure(figsize=(7.2, 6.4))
gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25], height_ratios=[1, 1], wspace=0.55, hspace=0.45)
gl = gs[:, 0].subgridspec(3, 1, hspace=0.75, height_ratios=[1.0, 1, 1])

# a: cascade
ax = fig.add_subplot(gl[0])
tot = casc.sum(numeric_only=True)
labs = ["Examined adults", "Device record", "10 h on 4 days", "UK Biobank rule", "22.8 h on 3 days"]
vals = [tot.examined_adults, tot.device_record_adults, tot.pass_R1, tot.pass_R2, tot.pass_R3]
cols = [C["grey"], C["dark"], RULE_COL["R1"], RULE_COL["R2"], RULE_COL["R3"]]
y = np.arange(len(vals))[::-1]
ax.barh(y, vals, color=cols, height=0.62, edgecolor="white", linewidth=0.3)
for yy, v in zip(y, vals):
    ax.text(v + 150, yy, f"{int(v):,}", va="center", fontsize=6.5)
ax.set_yticks(y, labs)
ax.set_xlim(0, max(vals) * 1.28)
ax.set_xlabel("Adults, NHANES 2011–2014")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.set_xticks([0, 4000, 8000, 12000])
panel(ax, "a")

# b: unobserved share by clock hour
ax = fig.add_subplot(gl[1])
pal = {"<=1.3": C["wr"], "1.3-3.5": C["grey"], ">=3.5": C["rule"]}
for g, col in pal.items():
    d = hd[(hd.pir_group == g) & (hd.axis == "hour")]
    ax.plot(d["index"] + 0.5, d.pct_unobserved, color=col, label=f"PIR {LEV_LAB.get(g, g)}")
ax.set_xlim(0, 24)
ax.set_xticks([0, 6, 12, 18, 24], ["00:00", "06:00", "12:00", "18:00", "24:00"])
ax.set_ylabel("Unobserved, %")
ax.set_xlabel("Clock time")
ax.set_ylim(0, None)
ax.legend(loc="lower left", fontsize=6, handlelength=1.2, ncol=3, bbox_to_anchor=(0, 1.0), borderaxespad=0.1,
          columnspacing=0.8)
panel(ax, "b")

# c: by day of wear
ax = fig.add_subplot(gl[2])
for g, col in pal.items():
    d = hd[(hd.pir_group == g) & (hd.axis == "day")]
    ax.plot(d["index"], d.pct_unobserved, color=col, marker="o", ms=2.5)
ax.set_xticks(range(1, 8))
ax.set_xlabel("Day of wear (first full day = 1)")
ax.set_ylabel("Unobserved, %")
ax.set_ylim(0, None)
panel(ax, "c")

# d: weighted exclusion by subgroup
ax = fig.add_subplot(gs[:, 1])
rows, ylab, ypos, yy = [], [], [], 0
heads = []
for v in ORDER:
    heads.append((yy, VAR_LAB[v]))
    yy -= 1
    for lev in ORDER[v]:
        ylab.append(LEV_LAB.get(lev, lev))
        ypos.append(yy)
        for r in RULE_LAB:
            q = exc[(exc.rule == r) & (exc.variable == v) & (exc.level == lev)]
            if len(q):
                rows.append({"y": yy, "rule": r, "variable": v, "level": lev, **q.iloc[0][["pct_excluded", "lo", "hi", "n"]].to_dict()})
        yy -= 1
    yy -= 0.4
d = pd.DataFrame(rows)
off = {"R1": 0.22, "R2": 0.0, "R3": -0.22}
for r in RULE_LAB:
    q = d[d.rule == r]
    ax.errorbar(q.pct_excluded, q.y + off[r], xerr=[q.pct_excluded - q.lo, q.hi - q.pct_excluded], fmt="o", ms=2.6,
                color=RULE_COL[r], elinewidth=0.7, capsize=0, label=RULE_LAB[r])
    allv = exc[(exc.rule == r) & (exc.variable == "All")].pct_excluded.iloc[0]
    ax.axvline(allv, color=RULE_COL[r], lw=0.5, ls=":", label="_ref")
ax.set_yticks(ypos, ylab, fontsize=6.3)
for yh, lab in heads:
    ax.text(-0.025, yh, lab, fontsize=6.6, fontweight="bold", ha="right", va="center",
            transform=ax.get_yaxis_transform())
ax.set_ylim(min(ypos) - 0.8, 0.6)
ax.set_xlim(0, 26)
ax.set_xlabel("Excluded (survey-weighted), %")
ax.legend(loc="lower right", fontsize=6.3, handletextpad=0.3)
ax.tick_params(axis="y", length=0)
panel(ax, "d")
for t in ax.texts:
    t._allow_overlap = True

save(fig, "Fig2_exclusion", {"cascade": casc, "unobserved_by_hour_day": hd, "exclusion_by_subgroup": d})
