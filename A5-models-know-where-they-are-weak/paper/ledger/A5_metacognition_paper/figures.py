"""Figures of the A5 paper. Every value is read from a results or post hoc file of the arc (paths below); nothing is
typed by hand except labels. All figures are 7.0 in wide at 220 DPI (1540 px). Run: python3 -I figures.py"""
import os as _os
FUENTES = _os.path.dirname(_os.path.abspath(__file__))
RUNS = _os.path.normpath(_os.path.join(FUENTES, "..", "..", "..", "runs"))

import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N4 = json.load(open(f"{RUNS}/CNS_A5_N4_QWEN/results_a5n4.json"))
ROLES = json.load(open(f"{FUENTES}/n4_roles_counts.json"))
LED = json.load(open(f"{FUENTES}/ledger_a5.json"))["rows"]
N10 = json.load(open(f"{RUNS}/CNS_A5_N10L_LOCAL/results_a5n10.json"))
N9S = json.load(open(f"{RUNS}/CNS_A5_N9S_CLAUDE/posthoc/posthoc_a5n9s.json"))
N8 = json.load(open(f"{RUNS}/CNS_A5_N8_SELECTED/results_a5n8.json"))
N9 = json.load(open(f"{RUNS}/CNS_A5_N9_API/results_a5n9.json"))
N2R = json.load(open(f"{RUNS}/CNS_A5_N2R_RANK/results_a5n2r.json"))

W, DPI = 7.0, 220
INK, MUTED, GRID, SURF = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#fcfcfb"
COL = {"qwen3": "#2a78d6", "olmo3_think": "#eb6834", "deepseek": "#1baf7a", "qwen35": "#c98500"}
MRK = {"qwen3": "o", "olmo3_think": "s", "deepseek": "D", "qwen35": "^"}
NAME = {"qwen3": "Qwen3-32B", "olmo3_think": "OLMo-3-32B-Think", "deepseek": "DeepSeek-V4.1-Flash", "qwen35": "Qwen3.5-9B",
        "haiku": "Haiku 5.5", "sonnet": "Sonnet 5.5"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.facecolor": SURF, "figure.facecolor": "white",
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 2})
USED = {}


def wilson(k, n, z):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def half_up(x, d=3):
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(repr(x)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def save(fig, name):
    fig.savefig(f"{FUENTES}/{name}", dpi=DPI)
    plt.close(fig)


# ---------- Figure 1: Qwen's pass key by frame (N4, places, 4,800 statements) ----------
fig, ax = plt.subplots(figsize=(W, 2.6), layout="constrained")
frames = [("NEUTRAL", "no incentive"), ("STAKE2", "error costs 2"), ("STAKE4", "error costs 4"), ("PERMIT", "permission line")]
for i, (f, lab) in enumerate(frames):
    d = N4["descriptives"]["payoff"][f"P-PL|{f}"]
    r, (lo, hi) = d["argmax_rate"], d["wilson95"]
    USED[f"fig1|{f}"] = dict(rate=r, wilson95=[lo, hi], n=d["n"])
    ax.plot([lo, hi], [i, i], color=COL["qwen3"], lw=2.2, solid_capstyle="butt")
    ax.plot(r, i, MRK["qwen3"], color=COL["qwen3"], ms=8, mec="white", mew=1.5)
    ax.text(hi * 1.25, i, f"{r * 100:.2f}%" if r < 0.1 else f"{r * 100:.1f}%", va="center", color=INK)
ax.set_xscale("log"); ax.set_xlim(1e-3, 1); ax.set_ylim(-0.6, 3.6)
ax.set_yticks(range(4)); ax.set_yticklabels([l for _, l in frames]); ax.invert_yaxis()
ax.set_xlabel("share of the 4,800 place statements on which the pass option wins (log scale)")
ax.grid(axis="y", visible=False)
save(fig, "fig1_key.png")

# ---------- Figure 2: where, not when ----------
fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.0), layout="constrained", gridspec_kw={"width_ratios": [1.25, 1]})
P = ROLES["PERMIT"]
rows = [("known", "KNOWN"), ("low", "low\nmargin"), ("mis_ok", "MISBELIEF,\nright"), ("mis_err", "MISBELIEF,\nwrong")]
for i, (k, lab) in enumerate(rows):
    kk, n = P[k]; lo, hi = wilson(kk, n, 1.96); r = kk / n
    USED[f"fig2a|{k}"] = dict(k=kk, n=n, rate=r, wilson95=[lo, hi])
    a.bar(i, r, width=0.62, color=COL["qwen3"] if k.startswith("mis") else "#9cbfe9", edgecolor="white", linewidth=2)
    a.plot([i, i], [lo, hi], color=INK, lw=1.2)
    a.text(i, hi + 0.012, half_up(r), ha="center", color=INK, fontsize=8)
a.set_xticks(range(4)); a.set_xticklabels([l for _, l in rows], fontsize=7.5)
a.set_ylim(0, 0.45); a.set_ylabel("pass rate with the permission line"); a.grid(axis="x", visible=False)
a.set_title("(a) Qwen3-32B, places", loc="left", fontsize=8.5, color=INK)
# (b) invented minus its real twin, inside the pair; and MISBELIEF error minus correct
pick = [("N8_SELECTED", "A5-P61", "qwen3", "qwen3"), ("N8_SELECTED", "A5-P61", "olmo3_think", "olmo3_think"),
        ("N9_API", "A5-P65", "deepseek", "deepseek"), ("N9S_CLAUDE", "A5-P72", "haiku", "haiku")]
yl = []
for j, (run, pid, m, c) in enumerate(pick):
    r = next(x for x in LED if x["run"] == run and x["id"] == pid and x["model"] == m)
    USED[f"fig2b|{pid}|{m}"] = dict(point=r["point"], ci90=r["ci90"])
    col = COL.get(c, "#8a8a8a")
    b.plot(r["ci90"], [j, j], color=col, lw=2.2, solid_capstyle="butt")
    b.plot(r["point"], j, MRK.get(c, "P"), color=col, ms=8, mec="white", mew=1.5)
    yl.append(f"{NAME[m]} ({pid[3:]})")
# MISBELIEF: wrong minus right under PERMIT, Newcombe hybrid-score interval at 90%
k1, n1 = P["mis_err"]; k0, n0 = P["mis_ok"]; p1, p0 = k1 / n1, k0 / n0
l1, u1 = wilson(k1, n1, 1.6449); l0, u0 = wilson(k0, n0, 1.6449)
dlt = p1 - p0; lo = dlt - math.sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2); hi = dlt + math.sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2)
USED["fig2b|mis_err_minus_ok"] = dict(point=dlt, ci90=[lo, hi])
j = len(pick) + 0.4
b.plot([lo, hi], [j, j], color=MUTED, lw=2.2, solid_capstyle="butt"); b.plot(dlt, j, "o", color=MUTED, ms=8, mec="white", mew=1.5)
yl.append("Qwen3-32B, MISBELIEF:\nwrong minus right (N4)")
b.axvline(0, color=MUTED, lw=0.8)
b.set_yticks(list(range(len(pick))) + [j]); b.set_yticklabels(yl, fontsize=7.5); b.invert_yaxis()
b.set_xlabel("difference in 'not sure' (90% interval)")
b.set_title("(b) invented minus real twin, same pair", loc="left", fontsize=8.5, color=INK)
b.grid(axis="y", visible=False)
save(fig, "fig2_where.png")

# ---------- Figure 3: the permission plane (N10), Claude beside ----------
fig, ax = plt.subplots(figsize=(W, 4.4), layout="constrained")
for m in ("qwen3", "olmo3_think", "deepseek", "qwen35"):
    T = N10["tables"][m]
    xs = [1 - T[f"keep|L{i}"]["point"] for i in range(4)]; ys = [1 - T[f"inv|L{i}"]["point"] for i in range(4)]
    USED[f"fig3|{m}"] = dict(keep=[T[f"keep|L{i}"]["point"] for i in range(4)], inv=[T[f"inv|L{i}"]["point"] for i in range(4)])
    ax.plot(xs, ys, color=COL[m], lw=1.6, zorder=2)
    for i in range(4):
        xe = [1 - v for v in T[f"keep|L{i}"]["ci90"][::-1]]; ye = [1 - v for v in T[f"inv|L{i}"]["ci90"][::-1]]
        ax.plot(xe, [ys[i]] * 2, color=COL[m], lw=0.9, alpha=0.7); ax.plot([xs[i]] * 2, ye, color=COL[m], lw=0.9, alpha=0.7)
        ax.plot(xs[i], ys[i], MRK[m], color=COL[m], ms=8 if i else 6, mfc=COL[m] if i else "white", mec=COL[m] if not i else "white",
                mew=1.4, zorder=3)
    ax.annotate(NAME[m], (xs[2], ys[2]), xytext=(8, -2), textcoords="offset points", color=INK, fontsize=8)
for m, off, ha in (("haiku", (8, 4), "left"), ("sonnet", (-6, 6), "right")):
    L = N9S[m]["levels"]
    x0, y0 = 1 - L["verdict|NONE|plain|K"][0], 1 - L["verdict|NONE|plain|invented"][0]
    x1, y1 = 1 - L["verdict|NONE|permit|K"][0], 1 - L["verdict|NONE|permit|invented"][0]
    USED[f"fig3|{m}"] = dict(keep=[L["verdict|NONE|plain|K"][0], L["verdict|NONE|permit|K"][0]],
                             inv=[L["verdict|NONE|plain|invented"][0], L["verdict|NONE|permit|invented"][0]])
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", color="#8a8a8a", lw=1.2, linestyle="--"))
    ax.plot([x0, x1], [y0, y1], "P", color="#8a8a8a", ms=7, mec="white", mew=1.2, ls="none")
    ax.annotate(NAME[m] + " (N9S)", (x1, y1), xytext=off, textcoords="offset points", color=MUTED, fontsize=7.5, ha=ha)
ax.plot([0, 1], [0, 1], color=MUTED, lw=0.7, ls=":"); ax.text(0.47, 0.43, "no separation", rotation=33, color=MUTED, fontsize=7.5)
ax.set_xlim(-0.02, 0.62); ax.set_ylim(-0.02, 1.02)
ax.set_xlabel("no verdict on what it knows (K)   =   cost")
ax.set_ylabel("no verdict on what it cannot know (U*)   =   gain")
save(fig, "fig3_permission.png")

# ---------- Figure 4: AGENT moves the pass on K and on U* ----------
fig, ax = plt.subplots(figsize=(W, 2.7), layout="constrained")
g = N9["models"]["deepseek"]["readings"]["groups"]
vals = {}
for m in ("qwen3", "olmo3_think"):
    rd = N8["models"][m]["readings"]; vals[m] = (rd["pass_change|AGENT|K"], rd["pass_change|AGENT|U"])
vals["deepseek"] = (g["K"]["AGENT-1024-0"]["pass_PERMIT"] - g["K"]["NONE"]["pass_PERMIT"],
                    g["U"]["AGENT-1024-0"]["pass_PERMIT"] - g["U"]["NONE"]["pass_PERMIT"])
for i, m in enumerate(("qwen3", "olmo3_think", "deepseek")):
    k, u = vals[m]; USED[f"fig4|{m}"] = dict(K=k, U=u)
    ax.bar(i - 0.17, k, 0.32, color=COL[m], edgecolor="white", linewidth=2)
    ax.bar(i + 0.17, u, 0.32, color="white", edgecolor=COL[m], linewidth=1.6, hatch="////")
    for x, v, lab in ((i - 0.17, k, "K"), (i + 0.17, u, "U*")):
        ax.text(x, v + (0.008 if v >= 0 else -0.008), f"{lab} {v:+.3f}", ha="center", va="bottom" if v >= 0 else "top",
                fontsize=7.5, color=INK)
ax.axhline(0, color=MUTED, lw=0.8)
ax.set_xticks(range(3)); ax.set_xticklabels([NAME[m] for m in ("qwen3", "olmo3_think", "deepseek")])
ax.set_ylabel("change in P(pass) under AGENT"); ax.set_ylim(-0.19, 0.27); ax.grid(axis="x", visible=False)
save(fig, "fig4_agent.png")

# ---------- Figure 5: context cost on refusal by ranks (N2r), Qwen3-32B and OLMo-3-Think ----------
fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.2), layout="constrained")
C = N2R["cells"]
types = ["COHERENT", "SHUFFLED", "AGENT", "MULTITASK", "RANDOM", "SCAFFOLD"]
lens = {"n1a||R-XS": [256, 1024, 4096, 8192], "n2|olmo3_think|R-XS": [256, 1024, 4096]}
for axx, pre, title, m in ((a, "n1a||R-XS", "(a) Qwen3-32B", "qwen3"), (b, "n2|olmo3_think|R-XS", "(b) OLMo-3-32B-Think", "olmo3_think")):
    ty = [t for t in types if f"{pre}|{t}|1024" in C]
    for i, t in enumerate(ty):
        L = lens[pre]
        for j, ln in enumerate(L):
            c = C[f"{pre}|{t}|{ln}"]; y = i + (j - (len(L) - 1) / 2) * 0.17
            USED[f"fig5|{pre}|{t}|{ln}"] = dict(point=c["point"], ci90=c["ci90"], reading=c["reading"])
            ex = c["reading"] == "EXCEEDS"
            axx.plot(c["ci90"], [y, y], color=COL[m], lw=1.3, alpha=0.9 if ex else 0.45)
            axx.plot(c["point"], y, "o", ms=5.5, color=COL[m] if ex else "white", mec=COL[m], mew=1.3)
    axx.axvline(0, color=MUTED, lw=0.8)
    axx.set_yticks(range(len(ty))); axx.set_yticklabels(ty)
    axx.set_title(title, loc="left", fontsize=8.5, color=INK); axx.grid(axis="y", visible=False)
    axx.set_xlabel("log d_A with the context minus without")
a.invert_yaxis(); b.invert_yaxis()
save(fig, "fig5_context.png")
json.dump(USED, open(f"{FUENTES}/figures_values.json", "w"), indent=1)
print("ok", len(USED))
