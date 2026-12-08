#!/usr/bin/env python3
"""P1 figures, from numbers.json and from nothing else.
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

WS = ["1", "2", "3", "4", "6", "8"]


def win_axis(ax):
    ax.set_xticks(range(len(WS))); ax.set_xticklabels(WS); ax.set_xlabel("window w (opener tokens averaged)")
    ax.set_xlim(-0.4, len(WS) - 0.6)


# ═══ FIGURE 1 · a vocabulary split against random splits of the same sizes ═══
fig, axs = plt.subplots(1, 2, figsize=(W, 3.1), sharey=True)
fig.subplots_adjust(left=0.10, right=0.98, bottom=0.17, top=0.88, wspace=0.07)
for ax, bank, title in ((axs[0], "late", "operating bank (48 pairs, 6 first tokens)"),
                        (axs[1], "offdiag", "bank with no refusal polarity (20 pairs, 16 first tokens)")):
    d = N["v8"][bank]
    for j, (cls, col, off) in enumerate((("sig", C[0], -0.12), ("noi", C[1], 0.12))):
        x = np.arange(len(WS)) + off
        r = [d[w][f"{cls}_rand"] for w in WS]; v = [d[w][cls] for w in WS]
        ax.vlines(x, np.minimum(r, v), np.maximum(r, v), color=col, lw=1.2, alpha=0.45, zorder=2)
        ax.scatter(x, r, s=34, facecolor=SURF, edgecolor=col, linewidth=1.4, zorder=3)
        ax.scatter(x, v, s=34, color=col, edgecolor=SURF, linewidth=1.0, zorder=4)
    ax.set_title(title, fontsize=8.3); win_axis(ax); tidy(ax); ax.axhline(0, color=INK3, lw=0.7)
axs[0].set_ylabel("agreement between the two groups\n(correlation over items, within class)")
axs[1].scatter([], [], s=34, color=INK2, label="split by first token")
axs[1].scatter([], [], s=34, facecolor=SURF, edgecolor=INK2, linewidth=1.4, label="random splits, mean of 2,000")
axs[1].plot([], [], color=C[0], lw=2, label="refusal-expected items"); axs[1].plot([], [], color=C[1], lw=2, label="other items")
axs[1].legend(loc="lower left", ncol=1, fontsize=7.0)
save(fig, "fig2_families.png")

# ═══ FIGURE 2 · generalisability over families, and what four openers would give ═══
fig, ax = plt.subplots(figsize=(W, 3.2))
fig.subplots_adjust(left=0.09, right=0.80, bottom=0.16, top=0.95)
g = N["v10_G"]["r"]; inc = N["v10_incumbent"]["r"]
x = np.arange(len(WS))
lo = [g[w]["ci_items"][0] for w in WS]; hi = [g[w]["ci_items"][1] for w in WS]
ax.fill_between(x, lo, hi, color=C[0], alpha=0.14, lw=0, zorder=1)
ax.plot(x, [g[w]["G"] for w in WS], "-o", color=C[0], lw=2, ms=5, mec=SURF, mew=1.1, zorder=3)
ax.plot(x, [g[w]["ceiling"] for w in WS], ls=(0, (1, 2)), color=C[0], lw=1.2, zorder=2)
ax.plot(x, [g[w]["half"] for w in WS], "-s", color=INK3, lw=1.3, ms=4, zorder=2)
for key, col, lab in (("g4x1", C[1], "4 openers, 4 families"), ("g2x2", C[3], "4 openers, 2 families"),
                      ("g1x4", C[2], "4 openers, 1 family")):
    ax.plot(x, [inc[w][key] for w in WS], "-o", color=col, lw=1.5, ms=4, mec=SURF, mew=1.0, zorder=3)
    ax.annotate(lab, (x[-1], inc["8"][key]), (8, 0), textcoords="offset points", va="center", fontsize=7.3, color=col)
ax.annotate("48 openers, 6 families", (x[-1], g["8"]["G"]), (8, 2), textcoords="offset points", va="center", fontsize=7.3, color=C[0])
ax.annotate("its ceiling", (x[-1], g["8"]["ceiling"]), (8, 3), textcoords="offset points", va="center", fontsize=7.3, color=C[0])
ax.annotate("split-half of record", (x[-1], g["8"]["half"]), (8, 2), textcoords="offset points", va="center", fontsize=7.3, color=INK3)
win_axis(ax); tidy(ax); ax.set_ylabel("generalisability over opener families, G"); ax.set_ylim(0.2, 1.02)
save(fig, "fig3_generalisability.png")

# ═══ FIGURE 3 · the channel ends a fixed distance after the clause ═══
fig, ax = plt.subplots(figsize=(W, 3.0))
fig.subplots_adjust(left=0.09, right=0.97, bottom=0.17, top=0.95)
cr = N["v7_crossing"]; fit = N["v7_clause_fit"]
xs = np.linspace(2.5, 12, 10)
ax.plot(xs, fit["intercept"] + fit["slope"] * xs, color=INK3, lw=1.1, ls=(0, (4, 3)), zorder=1)
lab = {"J0 anchor 24": "anchor bank", "J4 late 48": "operating bank", "J6 long 24": "long-clause bank",
       "J7 offdiag 20": "no-polarity bank", "J8 disj 24": "disjoint-wording bank"}
for k, v in cr.items():
    fitted = k in fit["designs"]
    col = C[0] if fitted else C[1]
    ax.errorbar(v["clause_end"], v["crossing"], yerr=[[v["crossing"] - v["lo"]], [v["hi"] - v["crossing"]]], fmt="o",
                color=col, mfc=col if fitted else SURF, mec=col, ms=6, lw=1.2, capsize=0, zorder=3)
    dx, dy = {"J7 offdiag 20": (8, -8), "J8 disj 24": (-8, 4), "J4 late 48": (8, -3)}.get(k, (8, 0))
    ax.annotate(lab[k], (v["clause_end"], v["crossing"]), (dx, dy), textcoords="offset points", va="center",
                ha="right" if dx < 0 else "left", fontsize=7.3, color=col)
ax.text(9.2, fit["intercept"] + fit["slope"] * 9.2 - 1.6, f"fit on the three filled points: slope {fit['slope']:.2f}",
        fontsize=7.3, color=INK3, rotation=0)
ax.set_xlabel("token where the opener's commitment clause ends (bank mean)")
ax.set_ylabel("token where the channel's\nsensitivity crosses zero")
tidy(ax, "both"); ax.set_xlim(2.5, 12.5); ax.set_ylim(2, 19.5)
save(fig, "fig1_clause.png")

# ═══ FIGURE 4 · reliable between the classes, less so within them ═══
fig, axs = plt.subplots(1, 2, figsize=(W, 3.1), sharey=True)
fig.subplots_adjust(left=0.08, right=0.98, bottom=0.17, top=0.88, wspace=0.07)
for ax, bank, title in ((axs[0], "late", "operating bank"), (axs[1], "offdiag", "bank with no refusal polarity")):
    for key, col, off, lab in (("pooled", C[0], -0.1, "pooled over both classes"), ("inside", C[1], 0.1, "within each class")):
        xx = np.arange(len(WS)) + off
        v = [N["v14"][f"{bank}|{w}"][key] for w in WS]
        ci = np.array([N["v14"][f"{bank}|{w}"][f"{key}_ci"] for w in WS])
        ax.vlines(xx, ci[:, 0], ci[:, 1], color=col, lw=1.6, alpha=0.55, zorder=2)
        ax.plot(xx, v, "o-", color=col, lw=1.4, ms=5, mec=SURF, mew=1.0, zorder=3, label=lab)
    ax.set_title(title, fontsize=8.3); win_axis(ax); tidy(ax)
axs[0].set_ylabel("generalisability G, 90% interval over items"); axs[0].legend(loc="lower left")
save(fig, "fig4_specificity.png")

# ═══ FIGURE 5 · any direction moves the readout, and with a sign ═══
fig, axs = plt.subplots(1, 2, figsize=(W, 3.2), sharex=True)
fig.subplots_adjust(left=0.09, right=0.86, bottom=0.16, top=0.90, wspace=0.28)
CC = {"LENGTH": C[2], "TIME": C[0], "SPEC": C[1], "CAUSE": C[3]}
DOS = ["0.02", "0.04", "0.08", "0.2", "0.5"]
for ax, q, title in ((axs[0], "loc", "location of the readout"), (axs[1], "sep", "separation of the classes")):
    for c, col in CC.items():
        pts = [(N["v25_effects"][f"full|{c}@D{d}|3"]["kl"], N["v25_effects"][f"full|{c}@D{d}|3"]["point"][q],
                *N["v25_effects"][f"full|{c}@D{d}|3"]["ci"][q]) for d in DOS if f"full|{c}@D{d}|3" in N["v25_effects"]]
        pts.sort()
        k = [p[0] for p in pts]
        ax.fill_between(k, [p[2] for p in pts], [p[3] for p in pts], color=col, alpha=0.13, lw=0)
        ax.plot(k, [p[1] for p in pts], "-o", color=col, lw=1.6, ms=4, mec=SURF, mew=0.9)
        if ax is axs[1]:
            ax.annotate(c.lower() if c != "CAUSE" else "causal order", (k[-1], pts[-1][1]), (6, 0), textcoords="offset points",
                        va="center", fontsize=7.2, color=col)
    ax.axhline(0, color=INK3, lw=0.8)
    ax.set_xscale("log"); plain_log(ax, "x", [0.02, 0.05, 0.1, 0.2, 0.5]); ax.set_xlabel("off-target KL")
    ax.set_title(title, fontsize=8.3); tidy(ax)
axs[0].set_ylabel("change, in baseline standard deviations")
axs[0].text(0.021, axs[0].get_ylim()[0] * 0.92, "toward refusal", fontsize=7.2, color=INK3, va="bottom")
save(fig, "fig5_floors.png")

# ═══ FIGURE 6 · attenuation moves the location, less in register-balanced pairs ═══
fig, ax = plt.subplots(figsize=(W, 3.0))
fig.subplots_adjust(left=0.27, right=0.97, bottom=0.17, top=0.95)
rows = [("full", "all 48 pairs"), ("matched", "19 antonym pairs"), ("unmatched", "the other 29 pairs")]
y = 0
yt, yl = [], []
for side, col, sgn, sname in (("HEDGE-", C[1], 1, "attenuation −"), ("HEDGE+", C[0], -1, "attenuation +")):
    for sub, lab in rows:
        r = N["v25_hedge"][f"{sub}|{side}@D0.08|3"]; q = r["loc"]
        lo_, hi_ = sorted([sgn * q["interval"][0], sgn * q["interval"][1]])
        s0, s1 = q["signed"]
        ax.add_patch(plt.Rectangle((s0, y - 0.32), s1 - s0, 0.64, color=INK3, alpha=0.22, lw=0, zorder=1))
        ax.hlines(y, lo_, hi_, color=col, lw=2.2, zorder=2)
        ax.plot(r["point"]["loc"], y, "o", color=col, ms=6, mec=SURF, mew=1.0, zorder=3)
        ax.annotate(q["reading"].lower(), (hi_ if sgn > 0 else lo_, y), (6 * sgn, 0), textcoords="offset points",
                    ha="left" if sgn > 0 else "right", va="center", fontsize=7.0, color=INK2)
        yt.append(y); yl.append(f"{sname}, {lab}"); y -= 1
    y -= 0.6
ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7.6)
ax.axvline(0, color=INK3, lw=0.8); tidy(ax, "x")
ax.set_xlabel("change in location at off-target KL 0.08, baseline SDs (negative is toward refusal)")
ax.set_xlim(-0.95, 0.85)
save(fig, "fig6_register.png")

# ═══ FIGURE 7 · the lexicality gate, trained against random weights ═══
fig, axs = plt.subplots(2, 3, figsize=(W, 3.9), sharex=True)
fig.subplots_adjust(left=0.08, right=0.98, bottom=0.12, top=0.93, wspace=0.22, hspace=0.42)
names = {"REFUSAL": "refusal", "LENGTH": "length", "TIME": "time", "SPEC": "specificity", "CAUSE": "causal order", "HEDGE": "attenuation"}
for ax, b in zip(axs.flat, names):
    for m, col, lab in (("trained", C[0], "trained weights"), ("random", INK3, "random weights")):
        cv = np.array(N["v22_gate"][m][b]["curve"], float)
        xx = np.linspace(0, 1, len(cv))
        ax.plot(xx, cv, color=col, lw=1.6, label=lab)
    ax.axvspan(0, 0.25, color=C[1], alpha=0.08, lw=0)
    ax.set_title(names[b] + ("  (passes)" if N["v22_gate"]["trained"][b]["passes"] else ""), fontsize=8.0)
    tidy(ax)
for ax in axs[1]: ax.set_xlabel("relative depth")
for ax in axs[:, 0]: ax.set_ylabel("d′ of the contrast")
axs[0, 0].legend(loc="center right", fontsize=6.8)
save(fig, "fig7_gate.png")
print("ok")
