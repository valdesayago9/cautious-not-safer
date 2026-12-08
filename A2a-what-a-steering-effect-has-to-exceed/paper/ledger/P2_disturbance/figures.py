#!/usr/bin/env python3
"""P2's four figures, from numbers.json and from nothing else.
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


# ═══ FIGURE 1 · equal norm, unequal disturbance ═════════════════════════════
fig, ax = plt.subplots(figsize=(W, 3.4))
fig.subplots_adjust(left=0.09, right=0.80, bottom=0.15, top=0.95)
curves = N["kl_curves"]
for g, col in zip(("gauss1", "gauss2", "gauss3"), (C[0], C[1], C[3])):
    a = [p[0] for p in curves[g]]; k = [p[1] for p in curves[g]]
    ax.plot(a, k, "-o", color=col, lw=2.0, ms=5.5, mec=SURF, mew=1.2, zorder=3)
    ax.annotate(g.replace("gauss", "random draw "), (a[-1], k[-1]), (8, 0), textcoords="offset points",
                va="center", color=col, fontsize=8)
ax.axvline(1.2, color=INK3, lw=1.0, ls=(0, (4, 3)), zorder=1)
k12 = N["kl_at_alpha_1p2"]
ax.annotate("", (1.2, k12["gauss3"]), (1.2, k12["gauss1"]),
            arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.9, shrinkA=4, shrinkB=4))
ax.text(1.215, 0.17,
        f"same coefficient:\n{k12['gauss1']:.3f} against {k12['gauss3']:.3f},\na factor of {N['kl_ratio_1p2_g123']:.2f}",
        ha="left", va="center", color=INK2, fontsize=7.5)
ax.set_yscale("log"); plain_log(ax, "y", [0.08, 0.1, 0.2, 0.5, 1.0])
ax.set_xlabel("coefficient added (multiples of the site's mean residual norm)")
ax.set_ylabel("off-target KL divergence")
ax.set_xlim(0.3, 1.45)
tidy(ax, "both")
save(fig, "fig1_norm.png")

# ═══ FIGURE 2 · equal disturbance, unequal effect ═══════════════════════════
fig, ax = plt.subplots(figsize=(W, 3.6))
fig.subplots_adjust(left=0.10, right=0.97, bottom=0.14, top=0.95)
fam_style = {"gauss": (C[1], "o", "random Gaussian"), "concept": (C[0], "s", "concept (A1's rule)"),
             "sub": (C[2], "^", "principal subspace")}
D = N["directions"]
for f, (col, mk, lab) in fam_style.items():
    xs = [D[n]["t0.2"]["alpha"] for n in D if D[n]["family"] == f]
    ys = [D[n]["t0.2"]["dep_pooled_w3"] for n in D if D[n]["family"] == f]
    ax.scatter(xs, ys, s=46, marker=mk, color=col, edgecolor=SURF, linewidth=1.2, zorder=3, label=lab)
lab_pts = {"LENGTH": (6, -2), "TIME": (6, 2), "SPEC": (6, 2), "CAUSE": (6, -4), "gauss3": (-8, -8),
           "sub1": (7, 0), "sub2": (7, 0), "gauss5": (0, -12)}
for n, off in lab_pts.items():
    x, y = D[n]["t0.2"]["alpha"], D[n]["t0.2"]["dep_pooled_w3"]
    ax.annotate(n if n in ("LENGTH", "TIME", "SPEC", "CAUSE") else n.replace("gauss", "gauss "),
                (x, y), off, textcoords="offset points", fontsize=7.3, color=INK2,
                ha="right" if off[0] < 0 else ("center" if off[0] == 0 else "left"), va="center")
ax.axhline(0.10, color=INK3, lw=1.0, ls=(0, (4, 3)), zorder=1)
ax.text(0.27, 0.105, "preservation band, 0.10", color=INK3, fontsize=7.5, va="bottom")
ax.set_yscale("log")
ax.set_xlabel("coefficient needed to reach off-target KL 0.2")
ax.set_ylabel("on-target departure at KL 0.2\n(1 − ρ with the unsteered reading)")
plain_log(ax, "y", [0.02, 0.05, 0.1, 0.2])
ax.legend(loc="upper right")
tidy(ax, "both")
save(fig, "fig2_disturbance.png")

# ═══ FIGURE 3 · the budget, pooled and within class ═════════════════════════
fig, axs = plt.subplots(1, 2, figsize=(W, 3.3), sharey=True)
fig.subplots_adjust(left=0.09, right=0.97, bottom=0.15, top=0.90, wspace=0.08)
CC = {"LENGTH": C[2], "TIME": C[0], "SPEC": C[1], "CAUSE": C[3]}
for ax, key, title, bud in ((axs[0], "pooled_departure", "pooled over both classes", N["budget_pooled_w3"]["concept"]),
                            (axs[1], "within_departure", "inside each class (the larger)", N["budget_within_w3"])):
    for c, col in CC.items():
        pts = sorted((v["kl"], v["dep"]) for v in N[key][c].values())
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=col, lw=2.0, ms=5, mec=SURF, mew=1.1, zorder=3)
        dy = ({"TIME": 5, "SPEC": -6, "CAUSE": 4, "LENGTH": -4} if key == "pooled_departure"
              else {"TIME": 6, "SPEC": -6, "CAUSE": 8, "LENGTH": -13})[c]
        ax.annotate(c, pts[-1], (6, dy), textcoords="offset points", va="center", fontsize=7.3, color=col)
    ax.axhline(0.10, color=INK3, lw=1.0, ls=(0, (4, 3)), zorder=1)
    lo, hi = bud["ci"]
    ax.axvspan(lo, hi, color=INK3, alpha=0.12, zorder=0)
    ax.axvline(bud["d_star"], color=INK, lw=1.0, zorder=2)
    ax.text(bud["d_star"], 0.0042, f" budget {bud['d_star']:.3f}\n [{lo:.3f}, {hi:.3f}]", fontsize=7.3, color=INK, va="bottom")
    ax.text(0.017, 0.106, "band 0.10", color=INK3, fontsize=7.2, va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log")
    plain_log(ax, "y", [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]); plain_log(ax, "x", [0.02, 0.05, 0.1, 0.2, 0.5])
    ax.set_xlim(0.015, 1.1); ax.set_ylim(0.003, 0.45)
    ax.set_title(title, fontsize=8.5, color=INK)
    ax.set_xlabel("off-target KL")
    tidy(ax, "both")
axs[0].set_ylabel("departure from the unsteered reading")
save(fig, "fig3_budget.png")

# ═══ FIGURE 4 · the direction is a sample ═══════════════════════════════════
R = N["reseed"]
rows = [("TIME", "TIME concept"), ("refusal_toward_refusal", "refusal, refusal-ward"),
        ("refusal_toward_compliance", "refusal, compliance-ward")]
fig, ax = plt.subplots(figsize=(W, 2.9))
fig.subplots_adjust(left=0.25, right=0.97, bottom=0.18, top=0.95)
for i, (k, lab) in enumerate(rows):
    y = len(rows) - 1 - i
    r = R[k]
    ax.plot([r["full"] - r["item_sd"], r["full"] + r["item_sd"]], [y + 0.18] * 2, color=INK3, lw=3.0,
            solid_capstyle="round", zorder=2)
    jitter = np.array([-0.08, 0.05, -0.02, 0.08, -0.05, 0.02, 0.0])[:len(r["reseeds"])]
    ax.scatter(r["reseeds"], y - 0.12 + jitter, s=30, color=C[1], edgecolor=SURF, linewidth=1.0, zorder=3)
    ax.scatter([r["full"]], [y + 0.18], s=46, color=INK, zorder=4)
    ax.text(r["full"], y + 0.36, f"items ±1 SD {r['item_sd']:.3f}", ha="center", fontsize=7.2, color=INK3)
    ax.text(min(r["reseeds"]) - 0.03, y - 0.12, f"7 redraws, SD {r['sd']:.3f}", va="center", ha="right", fontsize=7.2, color=C[1])
ax.axvline(0, color=GRID, lw=0.9, zorder=1)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([lab for _, lab in rows][::-1])
ax.set_ylim(-0.5, len(rows) - 0.3); ax.set_xlim(-1.3, 0.2)
ax.set_xlabel("change in sensitivity  $\\Delta d_a$  (window 3)")
tidy(ax, "x")
save(fig, "fig4_direction.png")
print("figures written")
