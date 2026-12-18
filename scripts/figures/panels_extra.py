"""Panels shown in the supplementary figures: calibration and subgroups of the criterion, score dependence, hour
occlusion and income shift, and the robustness and hip-device details."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figstyle import C, RES

R = RES / "09_reliability"
RI = RES / "18_interpret/dev7"


def calibration(ax):
    cb = pd.read_csv(R / "dev7/calibration_bins.tsv", sep="\t")
    q = cb[cb.outcome == "steps"]
    for m, c, l in [("WR", C["wr"], "WearRecover"), ("GBM", C["gbm"], "Gradient-boosted")]:
        z = q[q.model == m]
        ax.plot(100 * z.pred, 100 * z.obs, marker="o", ms=3, color=c, label=l)
    ax.plot([0, 100], [0, 100], color=C["grey"], lw=0.6, ls=":")
    ax.set_xlabel("Predicted probability within\n500 steps/day, %")
    ax.set_ylabel("Observed within 500 steps/day, %")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.legend(loc="upper left", fontsize=6.2)
    return q


def subgroup(ax):
    sg = pd.read_csv(R / "dev7/subgroup.tsv", sep="\t")
    lv = [("age_group", "20-39", "Age 20–39"), ("age_group", "40-59", "Age 40–59"), ("age_group", "60+", "Age ≥60"),
          ("female", "0", "Men"), ("female", "1", "Women"), ("pir_group", "<=1.3", "Income ratio ≤1.3"),
          ("pir_group", "1.3-3.5", "Income ratio 1.3–3.5"), ("pir_group", ">=3.5", "Income ratio ≥3.5"),
          ("race", "NH White", "Non-Hispanic White"), ("race", "NH Black", "Non-Hispanic Black"),
          ("race", "Mexican American", "Mexican American"), ("education", "<HS", "Below high school"),
          ("education", "College+", "College graduate")]
    sg["level"] = sg.level.astype(str)
    z = sg[(sg.outcome == "steps") & (sg.model == "WR")]
    for i, (v, l_, _) in enumerate(lv):
        r = z[(z.variable == v) & (z.level == l_)].iloc[0]
        ax.errorbar(100 * r.exceed, -i, xerr=[[100 * (r.exceed - r.exceed_lo)], [100 * (r.exceed_hi - r.exceed)]],
                    fmt="o", ms=3, color=C["wr"], elinewidth=0.7)
    ax.axvline(10, color=C["grey"], lw=0.6, ls=":")
    ax.set_yticks(-np.arange(len(lv)), [l for *_, l in lv], fontsize=6.2)
    ax.set_xlabel("Retained with error\n> 500 steps/day, %")
    ax.set_xlim(0, 15)
    return z


def dependence(ax):
    dep = pd.read_csv(RI / "shap_dependence_probability.tsv", sep="\t")
    for f, col, lab in [("exp_steps_missed", C["wr"], "Expected share of steps missed"),
                        ("frac_missing", C["rule"], "Fraction of week unobserved")]:
        z = dep[dep.feature == f]
        ax.plot(100 * z.x, z.shap, "o-", ms=2.5, color=col, label=lab)
    ax.axhline(0, color=C["grey"], lw=0.5)
    ax.set_xlabel("Percentage of the week")
    ax.set_ylabel("Contribution to calibrated\nprobability (SHAP)")
    ax.legend(fontsize=6, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.2, borderaxespad=0.2)
    return dep


def occlusion(ax):
    oc = pd.read_csv(RI / "occlusion_by_hour.tsv", sep="\t")
    ax2 = ax.twinx()
    w = oc[oc.model == "WR"]
    ax2.bar(w.hour, w.hour_steps, 0.8, color=C["light"], zorder=0)
    ax2.set_ylabel("Mean steps in that hour", color=C["grey"])
    ax2.tick_params(axis="y", colors=C["grey"])
    ax2.spines["right"].set_visible(True)
    for mod, col, lab in [("WR", C["wr"], "WearRecover"), ("GBM", C["gbm"], "Gradient-boosted")]:
        z = oc[oc.model == mod]
        ax.plot(z.hour, z.d_width90, "o-", ms=2, color=col, label=lab, zorder=3)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_xticks([0, 6, 12, 18, 23], ["0", "6", "12", "18", "23"])
    ax.set_xlabel("Hour removed on every day")
    ax.set_ylabel("Increase in 90% interval\nwidth, steps/day")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.legend(fontsize=6, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1.2, borderaxespad=0.2)
    return oc


def income_shift(ax):
    shift = pd.read_csv(RI / "selection_shift.tsv", sep="\t")
    lab = {"<=1.3": "Income ratio ≤1.3", "1.3-3.5": "Income ratio 1.3–3.5", ">=3.5": "Income ratio ≥3.5"}
    for i, k in enumerate(lab):
        r = shift[shift.pir_group == k].iloc[0]
        ax.plot([r.true_mean_retained_wr, r.true_mean_all], [-i, -i], color=C["light"], lw=2, zorder=1)
        ax.scatter(r.true_mean_all, -i, s=14, color=C["dark"], zorder=2, label="All participants" if i == 0 else None)
        ax.scatter(r.true_mean_retained_wr, -i, s=14, color=C["wr"], zorder=3,
                   label="Retained by criterion" if i == 0 else None)
    ax.set_yticks([0, -1, -2], list(lab.values()), fontsize=6.2)
    ax.set_ylim(-2.6, 0.6)
    ax.set_xlabel("True mean daily steps")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.legend(fontsize=6, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handletextpad=0.2, borderaxespad=0.2)
    return shift


def hip_bias(ax):
    er = pd.read_csv(RES / "13_external_eval/external_results.tsv", sep="\t").set_index("method")
    b = [("bias:WR", "WearRecover", C["wr"]), ("bias:GBM", "Gradient-boosted", C["gbm"]),
         ("bias:E2", "Same-time-of-day\nimputation", C["rule2"]), ("bias:E4", "Shrinkage", C["ukb"]),
         ("bias:VD600", "Valid-day mean, 10 h", C["rule"])]
    vals = [er.loc[k, "mae"] for k, *_ in b]
    ax.barh(range(len(b)), vals, color=[c for *_, c in b], height=0.6)
    ax.axvline(0, color=C["dark"], lw=0.6)
    ax.set_yticks(range(len(b)), [l for _, l, _ in b], fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlabel("Mean error, steps/day")
    ax.set_xlim(-2200, 2200)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}".replace("-", "−")))
    return pd.DataFrame({"estimator": [l.replace("\n", " ") for _, l, _ in b], "mean_error": vals})


def sensitivity(ax):
    sv = pd.read_csv(RES / "14_sensitivity/sensitivity_variants.tsv", sep="\t")
    var = [("Main analysis", "Main analysis"), ("Verisense revised step algorithm", "Verisense steps"),
           ("Troiano wear algorithm", "Troiano wear"),
           ("Unknown wear counted as non-wear", "Undetermined wear\nunobserved")]
    for i, (v, _) in enumerate(var):
        q = sv[sv.variant == v]
        wr = q[q.method == "WearRecover"].iloc[0]
        bq = q[q.method.str.startswith("Best")]
        if not len(bq):
            ax.text(2, i, "too few complete weeks\nto calibrate either", fontsize=5.6, va="center", color=C["dark"])
            continue
        br = bq.iloc[0]
        ax.plot([100 * br.retention, 100 * wr.retention], [i, i], color=C["light"], lw=2, zorder=1)
        ax.scatter(100 * br.retention, i, color=C["rule2"], marker="s", s=18, zorder=2,
                   label="Best wear-time rule" if i == 0 else None)
        ax.scatter(100 * wr.retention, i, color=C["wr"], s=18, zorder=3, label="WearRecover" if i == 0 else None)
    ax.set_yticks(range(len(var)), [l for _, l in var], fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlabel("Participants retained, %")
    ax.set_xlim(0, 100)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=5.9, handletextpad=0.2, borderaxespad=0.2)
    return sv
