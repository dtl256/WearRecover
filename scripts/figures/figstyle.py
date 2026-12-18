"""Shared figure style: fonts, colours, panel letters on shared rows/columns, overlap checks, saving.
Figure scripts read result tables only and write their plotting inputs to figures/source_data/."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
FIG = ROOT / "figures"
SRC = FIG / "source_data"
FIG.mkdir(exist_ok=True)
SRC.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.2, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "legend.frameon": False, "savefig.dpi": 300,
})

C = {"wr": "#C44E52", "gbm": "#DD8452", "rule": "#4C72B0", "rule2": "#64B5CD", "ukb": "#8172B3",
     "grey": "#8C8C8C", "dark": "#333333", "ok": "#55A868", "light": "#D9D9D9"}
STRUCT_COL = {"M1": "#8C8C8C", "M2": "#4C72B0", "M3": "#C44E52", "M4": "#55A868", "M6": "#8172B3"}
STRUCT_LAB = {"M1": "Random minutes", "M2": "Gaps of 1-12 h", "M3": "Same clock window daily",
              "M4": "Whole days", "M6": "Off when active"}


def panel(ax, letter):
    fig = ax.figure
    if not hasattr(fig, "_panel_labels"):
        fig._panel_labels = []
    fig._panel_labels.append((ax, letter))


def _overlap(a0, a1, b0, b1):
    inter = min(a1, b1) - max(a0, b0)
    return inter > 0.5 * min(a1 - a0, b1 - b0)


def align_panel_labels(fig, pad_pt=4.0, col_tol=0.07, overlap_cols=True):
    """Letters of panels in one row share the row's highest drawn top; letters of panels in one column
    share the column's leftmost drawn edge. Computed from the rendered extents, not per-panel offsets."""
    items = getattr(fig, "_panel_labels", [])
    if not items:
        return
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    rec = []
    for ax, letter in items:
        tb = inv.transform_bbox(ax.get_tightbbox(r))
        pos = ax.get_position()
        rec.append({"letter": letter, "x0": tb.x0, "top": tb.y1, "y0": pos.y0, "y1": pos.y1,
                    "px0": pos.x0, "px1": pos.x1})
    rows = []
    for it in sorted(rec, key=lambda d: -d["y1"]):
        for row in rows:
            same_col = any(min(it["px1"], o["px1"]) - max(it["px0"], o["px0"]) > 0 for o in row)
            if not same_col and any(_overlap(it["y0"], it["y1"], o["y0"], o["y1"]) for o in row):
                row.append(it)
                break
        else:
            rows.append([it])
    pad = pad_pt / 72 / fig.get_figheight()
    for row in rows:
        y = max(o["top"] for o in row) + pad
        for o in row:
            o["y"] = y
    parent = list(range(len(rec)))

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    for i in range(len(rec)):
        for j in range(i + 1, len(rec)):
            a, b = rec[i], rec[j]
            inter = min(a["px1"], b["px1"]) - max(a["px0"], b["px0"])
            wide = max(a["px1"] - a["px0"], b["px1"] - b["px0"])
            if (overlap_cols and inter > 0.5 * wide) or abs(a["x0"] - b["x0"]) < col_tol:
                parent[find(i)] = find(j)
    groups = {}
    for k, o in enumerate(rec):
        groups.setdefault(find(k), []).append(o)
    for col in groups.values():
        x = min(o["x0"] for o in col)
        for o in col:
            o["x"] = x
    for o in rec:
        fig.text(o["x"], o["y"], o["letter"], fontsize=11, fontweight="bold", ha="left", va="bottom")


def overlap_report(fig):
    """Pairs of overlapping text boxes, and text boxes that cover plotted lines, markers or bars."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    # tick labels outside the axis view limits are not drawn; leave them out
    hidden = set()
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lim), max(lim)
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                if not (lo - 1e-9 * abs(hi - lo) <= tk.get_loc() <= hi + 1e-9 * abs(hi - lo)):
                    hidden.update({id(tk.label1), id(tk.label2)})
    texts = [t for t in texts if id(t) not in hidden]
    boxes = [(t, t.get_window_extent(r)) for t in texts]
    issues = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            ta, tb_ = boxes[i][0], boxes[j][0]
            ra, rb = ta.get_rotation(), tb_.get_rotation()
            if ra and abs(ra - rb) < 1e-6:  # parallel rotated labels: compare distance across the text direction
                th = np.deg2rad(ra)
                pa = np.array(ta.get_transform().transform(ta.get_position()))
                pb = np.array(tb_.get_transform().transform(tb_.get_position()))
                sep = abs(np.dot(pb - pa, [-np.sin(th), np.cos(th)]))
                if sep > 1.05 * max(ta.get_fontsize(), tb_.get_fontsize()) * fig.dpi / 72:
                    continue
            if a.overlaps(b) and a.width > 0 and b.width > 0:
                inter_w = min(a.x1, b.x1) - max(a.x0, b.x0)
                inter_h = min(a.y1, b.y1) - max(a.y0, b.y0)
                if inter_w > 1 and inter_h > 1:
                    issues.append(f"text/text: '{boxes[i][0].get_text()[:30]}' x '{boxes[j][0].get_text()[:30]}'")
    for ax in fig.axes:
        data_pts = []
        for ln in ax.get_lines():
            if not ln.get_visible() or ln.get_label().startswith("_ref"):
                continue
            xy = ln.get_xydata()
            xy = xy[np.isfinite(xy).all(1)] if len(xy) else xy
            if len(xy):
                pix = ax.transData.transform(xy)
                if len(pix) > 1 and ln.get_linestyle() not in ("None", "", " "):
                    t_ = np.linspace(0, 1, 40)[None, :, None]
                    pix = (pix[:-1, None, :] * (1 - t_) + pix[1:, None, :] * t_).reshape(-1, 2)
                data_pts.append(pix)
        for coll in ax.collections:
            try:
                off = coll.get_offsets()
                if len(off):
                    data_pts.append(ax.transData.transform(np.asarray(off)))
            except Exception:
                pass
        pts = np.concatenate(data_pts) if data_pts else np.zeros((0, 2))
        ab = ax.get_window_extent(r)
        pts = pts[(pts[:, 0] >= ab.x0) & (pts[:, 0] <= ab.x1) & (pts[:, 1] >= ab.y0) & (pts[:, 1] <= ab.y1)]
        for t in ax.texts:
            if not t.get_visible() or not t.get_text().strip() or getattr(t, "_allow_overlap", False):
                continue
            bb = t.get_window_extent(r)
            if len(pts) and ((pts[:, 0] > bb.x0) & (pts[:, 0] < bb.x1) & (pts[:, 1] > bb.y0) & (pts[:, 1] < bb.y1)).any():
                issues.append(f"text/data: '{t.get_text()[:30]}'")
        leg = ax.get_legend()
        if leg is not None and len(pts):
            bb = leg.get_window_extent(r)
            if ((pts[:, 0] > bb.x0) & (pts[:, 0] < bb.x1) & (pts[:, 1] > bb.y0) & (pts[:, 1] < bb.y1)).any():
                issues.append(f"legend/data in axes '{ax.get_title()[:20]}'")
    return issues


def save(fig, name, source: dict[str, pd.DataFrame], col_tol=0.07, overlap_cols=True):
    align_panel_labels(fig, col_tol=col_tol, overlap_cols=overlap_cols)
    for k, df in source.items():
        df.to_csv(SRC / f"{name}_{k}.csv", index=False)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.04, dpi=300)
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight", pad_inches=0.04)
    issues = overlap_report(fig)
    (FIG / f"{name}_overlap.txt").write_text("\n".join(issues) or "no overlaps")
    print(name, "overlaps:", len(issues))
    for s in issues[:20]:
        print("  ", s)
    plt.close(fig)
