#!/usr/bin/env python3
"""P3 figures, from numbers.json and from nothing else.
Palette: the programme's light categorical set (validated: all checks pass on #FAFBFC;
worst adjacent tritan 6.0, so every series is also direct-labelled or shaped)."""
import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = json.load(open("numbers.json"))
DPI, W = 220, 7.0
SURF = "#FAFBFC"
C = ["#B03A1A", "#1F6E9C", "#5B7F3E", "#6B5AA6"]
INK, INK2, INK3 = "#1A2027", "#46525E", "#8A96A3"
GRID = "#DFE4E9"
plt.rcParams.update({
    "figure.dpi": DPI, "savefig.dpi": DPI,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8.5,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 7.5,
})


from matplotlib.ticker import FuncFormatter, FixedLocator, NullFormatter
PLAIN = FuncFormatter(lambda v, p: (f"{v:.3f}".rstrip("0").rstrip(".") if v < 1 else f"{v:g}"))


def plain_log(ax, axis, ticks):
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(FixedLocator(ticks)); a.set_major_formatter(PLAIN); a.set_minor_formatter(NullFormatter())


def tidy(ax, which="y"):
    ax.grid(axis=which, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(name, dpi=DPI, bbox_inches=None)
    plt.close(fig)

LV = [1, 2, 3, 4]
LVLAB = ["1", "2\nprimary", "3", "4\npast budget"]
SIDES = (("+", C[0], "toward refusal"), ("-", C[1], "toward compliance"))


def signed(point, iv):
    s = 1 if point >= 0 else -1
    a, b = s * iv[0], s * iv[1]
    return min(a, b), max(a, b)


def lvl_axis(ax):
    ax.set_xticks(LV); ax.set_xticklabels(LVLAB, fontsize=7.4); ax.set_xlim(0.6, 4.5)
    ax.axvspan(3.5, 4.5, color=INK3, alpha=0.10, lw=0, zorder=0)


# ═══ FIGURE 1 · the two sides in four numbers ═══
fig, axs = plt.subplots(2, 2, figsize=(W, 5.0))
fig.subplots_adjust(left=0.09, right=0.98, bottom=0.10, top=0.95, wspace=0.22, hspace=0.42)
panels = (("loc", "location (negative is toward refusal)", False), ("sep", "separation of the classes", False),
          ("lss", "spread of the refusal-expected class (× unsteered)", True), ("lsn", "spread of the other class (× unsteered)", True))
for ax, (q, title, ratio) in zip(axs.flat, panels):
    tr = (lambda v: math.exp(v)) if ratio else (lambda v: v)
    for lv in LV:
        f0, f1 = N["rows"][f"+|{lv}|3"]["q"][q]["signed_floor"]
        ax.add_patch(plt.Rectangle((lv - 0.18, tr(f0)), 0.36, tr(f1) - tr(f0), color=INK3, alpha=0.30, lw=0, zorder=1))
    for s, col, lab in SIDES:
        off = -0.07 if s == "+" else 0.07
        pts = [N["rows"][f"{s}|{lv}|3"]["point"][q] for lv in LV]
        ivs = [signed(p, N["rows"][f"{s}|{lv}|3"]["q"][q]["interval"]) for p, lv in zip(pts, LV)]
        x = np.array(LV) + off
        ax.vlines(x, [tr(i[0]) for i in ivs], [tr(i[1]) for i in ivs], color=col, lw=2.0, alpha=0.6, zorder=2)
        ax.plot(x, [tr(p) for p in pts], "-o", color=col, lw=1.6, ms=5, mec=SURF, mew=1.0, zorder=3, label=lab)
        hp = [N["hedge_points"][f"{s}|{lv}"][q] for lv in LV]
        ax.plot(x, [tr(p) for p in hp], ls=(0, (3, 2)), marker="x", ms=4, color=col, lw=1.0, alpha=0.8, zorder=2)
    ax.axhline(1 if ratio else 0, color=INK3, lw=0.8, zorder=1)
    ax.set_title(title, fontsize=8.2); lvl_axis(ax); tidy(ax)
for ax in axs[1]: ax.set_xlabel("dose level (matched off-target disturbance)")
axs[0, 0].plot([], [], ls=(0, (3, 2)), marker="x", color=INK2, lw=1.0, label="attenuation, same side")
axs[0, 0].add_patch(plt.Rectangle((0, 0), 0, 0, color=INK3, alpha=0.30, label="unrelated concepts"))
axs[0, 0].legend(loc="lower left", fontsize=6.8)
axs[0, 0].set_ylabel("baseline SDs"); axs[1, 0].set_ylabel("ratio")
save(fig, "fig1_four_numbers.png")

# ═══ FIGURE 2 · against attenuation, paired ═══
fig, axs = plt.subplots(1, 4, figsize=(W, 3.3), sharey=True)
fig.subplots_adjust(left=0.23, right=0.98, bottom=0.16, top=0.90, wspace=0.10)
rows = [(s, lv) for s in "+-" for lv in (1, 2, 3)]
names = {"loc": "location", "sep": "separation", "lss": "log spread,\nrefusal-expected", "lsn": "log spread,\nother"}
for ax, q in zip(axs, ("loc", "sep", "lss", "lsn")):
    for i, (s, lv) in enumerate(rows):
        c = N["comparison"][f"{s}|{lv}"][q]; y = -i - (0.6 if s == "-" else 0)
        lo, hi = signed(c["point"], c["interval"])
        col = C[0] if s == "+" else C[1]
        ax.add_patch(plt.Rectangle((-c["band"], y - 0.35), 2 * c["band"], 0.7, color=INK3, alpha=0.25, lw=0))
        ax.hlines(y, lo, hi, color=col, lw=2.0)
        mk = "o" if c["reading"] == "DISTINGUISHABLE" else "o"
        ax.plot(c["point"], y, mk, color=col if c["reading"] == "DISTINGUISHABLE" else SURF, mec=col, mew=1.3, ms=5.5)
    ax.axvline(0, color=INK3, lw=0.8); ax.set_title(names[q], fontsize=8.0); tidy(ax, "x")
    ax.set_xlim(-1.1, 1.1)
ys = [-i - (0.6 if s == "-" else 0) for i, (s, lv) in enumerate(rows)]
axs[0].set_yticks(ys)
axs[0].set_yticklabels([("refusal-ward" if s == "+" else "compliance-ward") + f", level {lv}" for s, lv in rows], fontsize=7.4)
fig.text(0.59, 0.03, "refusal direction minus attenuation of the same side, baseline SDs", ha="center", fontsize=8.0, color=INK2)
save(fig, "fig2_paired.png")

# ═══ FIGURE 3 · what c_a was made of ═══
fig, ax = plt.subplots(figsize=(W, 2.9))
fig.subplots_adjust(left=0.22, right=0.97, bottom=0.18, top=0.95)
arms = [("REFUSAL+", "refusal, refusal-ward"), ("HEDGE+", "attenuation +"),
        ("REFUSAL-", "refusal, compliance-ward"), ("HEDGE-", "attenuation −")]
y = 0; yt = []; yl = []
for name, lab in arms:
    s = name[-1]
    src = N["rows"][f"{s}|2|3"]["point"] if name.startswith("REF") else N["hedge_points"][f"{s}|2"]
    loc, ca = src["loc"], src["c_a"]; sc = ca - loc
    col = C[0] if s == "+" else C[1]
    ax.barh(y, loc, height=0.55, color=col, alpha=0.85 if name.startswith("REF") else 0.45, zorder=2)
    ax.barh(y, sc, left=loc, height=0.55, color=INK3, alpha=0.55, zorder=2, hatch="////", edgecolor=SURF, lw=0)
    ax.plot(ca, y, "D", color=INK, ms=5, zorder=3)
    yt.append(y); yl.append(lab); y -= 1
ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7.6); ax.axvline(0, color=INK3, lw=0.8); tidy(ax, "x")
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax.legend(handles=[Patch(color=INK2, label="location, in the unsteered σ"),
                   Patch(facecolor=INK3, alpha=0.55, hatch="////", edgecolor=SURF, label="scale term"),
                   Line2D([], [], marker="D", color=INK, lw=0, label=r"$\Delta c_a$, their sum")],
          loc="lower left", fontsize=7.0, ncol=1)
ax.set_xlabel("change at the primary level, baseline SDs")
save(fig, "fig5_decomposition.png")

# ═══ FIGURE 4 · seven redraws of the direction on each side ═══
fig, axs = plt.subplots(1, 4, figsize=(W, 2.8))
fig.subplots_adjust(left=0.07, right=0.98, bottom=0.18, top=0.87, wspace=0.35)
for ax, q in zip(axs, ("loc", "sep", "lss", "lsn")):
    for j, (s, col, lab) in enumerate(SIDES):
        full = N["rows"][f"{s}|2|3"]["point"][q]
        vals = N["reseed_values"][s][q]
        xj = j + np.linspace(-0.18, 0.18, len(vals))
        ax.scatter(xj, vals, s=16, color=col, alpha=0.8, zorder=3)
        ax.plot([j - 0.3, j + 0.3], [full, full], color=INK, lw=1.6, zorder=4)
    ax.axhline(0, color=INK3, lw=0.8); ax.set_xticks([0, 1]); ax.set_xticklabels(["toward\nrefusal", "toward\ncompliance"], fontsize=7.2)
    ax.set_title(names[q].replace("\n", " "), fontsize=7.8); tidy(ax); ax.set_xlim(-0.6, 1.6)
axs[0].set_ylabel("baseline SDs")
save(fig, "fig4_redraws.png")

# ═══ FIGURE 5 · the share of the move that is location ═══
fig, ax = plt.subplots(figsize=(W, 2.8))
fig.subplots_adjust(left=0.09, right=0.80, bottom=0.20, top=0.95)
for s, col, lab in SIDES:
    p = [N["classification"][f"{s}|{lv}"]["point"] for lv in LV]
    ci = np.array([N["classification"][f"{s}|{lv}"]["ci"] for lv in LV])
    ax.fill_between(LV, ci[:, 0], ci[:, 1], color=col, alpha=0.15, lw=0)
    ax.plot(LV, p, "-o", color=col, lw=1.8, ms=5, mec=SURF, mew=1.0)
    ax.annotate(lab, (4, p[-1]), (10, 0), textcoords="offset points", va="center", fontsize=7.4, color=col)
ax.axhline(0.5, color=INK3, lw=0.9, ls=(0, (4, 3)))
ax.text(2.6, 0.37, "dashed: location and separation equal", fontsize=7.0, color=INK3)
lvl_axis(ax); tidy(ax); ax.set_ylim(0.35, 1.02)
ax.set_ylabel("|location| / (|location| + |separation|)", fontsize=7.8); ax.set_xlabel("dose level")
save(fig, "fig3_proportion.png")
print("ok")
