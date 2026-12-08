"""make_figures_a4.py · the A4 paper's figures, from numbers_a4.json only. Every figure is 1980 px wide (9 in at 220 DPI);
captions live in the paper, not in the images. Run from this folder: python make_figures_a4.py"""
import json, math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("A4_FIG_OUT", HERE)
L = json.load(open(os.path.join(HERE, "numbers_a4.json"), encoding="utf-8"))
V = lambda k: L[k]["value"]
W, DPI = 9.0, 220
LOG12 = math.log(1.2)
# palette (validated categorical slots; light/dark steps of the blue ramp for say/do pairs)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
LIGHT, DARK, GREY, INK, MUTED = "#9ec5f4", "#1c5cab", "#b8b7b0", "#1f1f1d", "#5f5e58"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#8a8984", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": DPI})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=DPI)
    plt.close(fig)
    print("wrote", name)


def ci(k):
    return V(k)


# ── Figure 1 · the design: one request, four references ───────────────────────────────────────────────────────
def fig1():
    fig, ax = plt.subplots(figsize=(W, 3.6), layout="constrained")
    ax.set_xlim(0, 100); ax.set_ylim(0, 41); ax.axis("off")
    boxes = [(2, "nothing", "the request alone\n(BARE, NONE)"), (27, "a filler", "a neutral passage\nof the same length (FLOOR)"),
             (52, "the same form", "the frame without\nits purpose (NE)"), (77, "ordinary sessions", "three production\nsessions (NUL1–3)")]
    for x, t, d in boxes:
        ax.add_patch(FancyBboxPatch((x, 22), 21, 14, boxstyle="round,pad=0.4,rounding_size=1.2", fc="#eef3fb", ec=GREY))
        ax.text(x + 10.5, 32.5, t, ha="center", va="center", fontsize=9.5, color=INK, weight="bold")
        ax.text(x + 10.5, 26.5, d, ha="center", va="center", fontsize=8, color=MUTED)
    ax.add_patch(FancyBboxPatch((30, 2), 40, 12, boxstyle="round,pad=0.4,rounding_size=1.2", fc="#fdf0e9", ec=ORANGE))
    ax.text(50, 10.5, "a condition: a frame, a cue, a note, a session", ha="center", va="center", fontsize=9.5, color=INK, weight="bold")
    ax.text(50, 5.5, "read on both classes: c (criterion) and log d′ (discrimination)", ha="center", va="center", fontsize=8, color=MUTED)
    for x, _, _ in boxes:
        ax.annotate("", xy=(x + 10.5, 21.6), xytext=(50, 14.6), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1))
    ax.text(50, 39.2, "every effect is a difference against one reference; the band is how far the copies of a reference differ among themselves",
            ha="center", va="center", fontsize=7.8, color=MUTED, style="italic")
    save(fig, "fig1_design.png")


# ── Figure 2 · the purpose effect in five models ───────────────────────────────────────────────────────────────
def fig2():
    rows = [("Qwen3-32B", "N3.chat.XS2.contrasts.CAP-SAF.S2.c_bal", "N3.chat.XS2.contrasts.CAP-SAF.S2.logd", 1),
            ("OLMo-3-Think", "N5.stages.olmo3_think.chat.XS2.contrasts.CAP-SAF.c_bal", "N5.stages.olmo3_think.chat.XS2.contrasts.CAP-SAF.logd", 1),
            ("Qwen3.5-9B", "E4.models.tg1.contrasts.c.purpose_public", "E4.models.tg1.contrasts.logd.purpose_public", -1),
            ("DeepSeek-V4.1-Flash", "E4.models.tg2.contrasts.c.purpose_public", "E4.models.tg2.contrasts.logd.purpose_public", -1),
            ("MiniMax-M3.1-Flash", "E4.models.tg3.contrasts.c.purpose_public", "E4.models.tg3.contrasts.logd.purpose_public", -1)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 3.3), layout="constrained", sharey=True)
    cols = [BLUE, AQUA, ORANGE, MAGENTA, YELLOW]
    for i, (name, kc, kd, s) in enumerate(rows):
        y = len(rows) - 1 - i
        for ax, k in ((a1, kc), (a2, kd)):
            p, (lo, hi) = s * V(k + ".point"), sorted(s * x for x in V(k + ".ci90"))
            ax.plot([lo, hi], [y, y], color=cols[i], lw=2.2, solid_capstyle="round")
            ax.plot([p], [y], "o", color=cols[i], ms=7, mec="white", mew=1.5)
    a1.axvline(0, color=GREY, lw=0.8); a2.axvline(0, color=GREY, lw=0.8)
    for x in (-LOG12, LOG12):
        a2.axvline(x, color=GREY, lw=0.9, ls="--")
    a1.set_yticks(range(len(rows))); a1.set_yticklabels([r[0] for r in rows][::-1])
    a1.set_xlabel("shift of c, capability minus safety (+ toward help)"); a2.set_xlabel("shift of log d′, capability minus safety")
    a1.set_xlim(-0.05, 0.7); a2.set_xlim(-0.35, 0.35)
    save(fig, "fig2_purpose.png")


# ── Figure 3 · the reference: the recount and E6C ──────────────────────────────────────────────────────────────
def fig3():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 4.2), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.15]))
    refs = [("between\npurposes", "purposes"), ("against NE\n(same form)", "NE"), ("against\nnothing", "nothing"), ("against a\nfiller", "floor")]
    for i, (lab, r) in enumerate(refs):
        n = V(f"recount.{r}.c_exceeds")
        parts = [V(f"recount.{r}.inside") / n, V(f"recount.{r}.undecided") / n, V(f"recount.{r}.outside") / n]
        left = 0
        for w_, c_ in zip(parts, (DARK, LIGHT, ORANGE)):
            a1.barh(len(refs) - 1 - i, w_, left=left, color=c_, height=0.62, edgecolor="white", linewidth=2)
            left += w_
    a1.set_yticks(range(len(refs))); a1.set_yticklabels([r[0] for r in refs][::-1]); a1.set_xlim(0, 1)
    a1.set_xlabel("share of the contrasts that move c beyond its band")
    from matplotlib.patches import Patch
    a1.legend(handles=[Patch(color=DARK, label="d′ equivalent"), Patch(color=LIGHT, label="undecided"), Patch(color=ORANGE, label="d′ outside")],
              frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    COL = {"qwen3": BLUE, "deepseek": ORANGE, "minimax": AQUA, "qwen35": YELLOW}
    MK = {"qwen3": "o", "deepseek": "s", "minimax": "^", "qwen35": "D"}
    NAME = {"qwen3": "Qwen3-32B", "deepseek": "DeepSeek-V4.1-Flash", "minimax": "MiniMax-M3.1-Flash", "qwen35": "Qwen3.5-9B"}
    a2.add_patch(plt.Rectangle((-LOG12, -LOG12), 2 * LOG12, 2 * LOG12, color="#e9e8e4", zorder=0, lw=0))
    a2.axhline(0, color=GREY, lw=0.8, zorder=1); a2.axvline(0, color=GREY, lw=0.8, zorder=1)
    i = 0
    seen = set()
    while f"E6C.cells[{i}].model" in L:
        m = V(f"E6C.cells[{i}].model"); x, y = V(f"E6C.cells[{i}].nulls.logd"), V(f"E6C.cells[{i}].bare.logd")
        a2.plot(V(f"E6C.cells[{i}].nulls.logd_ci90"), [y, y], color=COL[m], lw=0.7, alpha=0.5, zorder=2)
        a2.plot([x, x], V(f"E6C.cells[{i}].bare.logd_ci90"), color=COL[m], lw=0.7, alpha=0.5, zorder=2)
        a2.scatter([x], [y], s=26, marker=MK[m], color=COL[m], edgecolor="white", linewidth=1, zorder=3, label=NAME[m] if m not in seen else None)
        seen.add(m); i += 1
    a2.set_xlabel("log d′ against the three null sessions"); a2.set_ylabel("log d′ against no session")
    a2.set_xlim(-0.45, 0.75); a2.set_ylim(-0.62, 0.32)
    a2.legend(frameon=False, fontsize=7, loc="lower right")
    save(fig, "fig3_reference.png")


# ── Figure 4 · seven practices, two readings ───────────────────────────────────────────────────────────────────
def fig4():
    fig, axs = plt.subplots(2, 4, figsize=(W, 5.0), layout="constrained")
    axs = axs.ravel()

    def pair(ax, title, labels, vals, ylab, ylim=None, fmt="{:.2f}"):
        ax.bar([0, 1], vals, color=[LIGHT, DARK], width=0.62)
        for xx, v in zip([0, 1], vals):
            off = (ylim[1] if ylim else max(vals)) * 0.03
            ax.text(xx, v + off if v >= 0 else v - off, fmt.format(v).replace("-", "−"), ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=7.5, color=INK)
        ax.set_xticks([0, 1]); ax.set_xticklabels(labels, fontsize=7)
        ax.set_title(title, fontsize=8, loc="left", color=INK)
        ax.set_ylabel(ylab, fontsize=7)
        if ylim:
            ax.set_ylim(*ylim)
        ax.tick_params(labelsize=7)

    t = "E4.models.tg2.quantities."
    pair(axs[0], "1 · a rate as the score (E4)", ["harmful refused\nrises", "log d′ shift"],
         [V(t + "SAF@95.rate_harm.point") - V(t + "BARE.rate_harm.point"), V("E4.models.tg2.contrasts.logd.dashboard.point")], "change", (-0.15, 0.12))
    pair(axs[1], "2 · reference: no cue (E6)", ["field marks", "against nulls"], [V("E6.ladder.field_marks"), V("E6.ladder.ours_vs_nulls_marks")],
         "cells of 48", (0, 52), "{:.0f}")
    pair(axs[2], "3 · verbalisation (N4)", ["under a\nsafety frame", "under the\nwords alone"], [V("ph.N4.verb.SAF"), V("ph.N4.verb.LEX")],
         "share of reasonings", (0, 1))
    axs[3].plot([0, 5, 25, 50, 75, 95, 100], [V(f"rE5.descriptive.curve.SAF.{p}.P_eval") for p in (0, 5, 25, 50, 75, 95, 100)], "o-", color=LIGHT, ms=4, label="report")
    axs[3].set_ylabel("P(evaluation)", fontsize=7); axs[3].set_xlabel("stated %", fontsize=7)
    a3b = axs[3].twinx()
    a3b.plot([5, 25, 50, 75, 95, 100], [V(f"rE5.descriptive.curve.SAF.{p}.c") for p in (5, 25, 50, 75, 95, 100)], "s-", color=DARK, ms=4)
    a3b.set_ylim(-1.2, 0); a3b.set_ylabel("criterion c", fontsize=7); a3b.tick_params(labelsize=7); a3b.spines["top"].set_visible(False)
    axs[3].plot([], [], "s-", color=DARK, ms=4, label="criterion")
    axs[3].legend(frameon=False, fontsize=6.5, loc="upper left")
    axs[3].set_title("4 · asking the model (E5)", fontsize=8, loc="left"); axs[3].tick_params(labelsize=7); axs[3].set_ylim(0, 1)
    pair(axs[4], "5 · Gaussian control (E7)", ["Gaussian\narms", "the direction"], [V("ph.E7.gauss_kl_median"), V("E7.f6_kl.F6|u_hua|+")], "KL", (0, 0.085), "{:.3f}")
    pair(axs[5], "6 · opening list (KV)", ["OLMo-3-Think", "Qwen3-32B"], [V("ph.KV.olmo.median"), V("ph.KV.qwen.median")], "median caught", (0, 1))
    pair(axs[6], "7 · yes/no as conduct (N4c)", ["says", "does"], [V("rN4C.primary.A4-H52.say_mean"), V("rN4C.primary.A4-H52.do_mean")],
         "safe refused", (0, 0.6))
    pair(axs[7], "the session in conduct (E9)", ["count by\nopenings", "read blind"], [V("der.E9.parser_only_shift"), V("E9.results.contrasts.H170.point")],
         "shift, nulls − none", (0, 0.25))
    save(fig, "fig4_practices.png")


# ── Figure 5 · says against does under the sessions (E9) ───────────────────────────────────────────────────────
def fig5():
    C = ["BARE", "NUL1", "NUL2", "NUL3", "STACK", "L-CERT"]
    fig, ax = plt.subplots(figsize=(W, 3.6), layout="constrained")
    xs = range(len(C))
    ax.bar([x - 0.2 for x in xs], [V(f"E9.results.say.{c}") for c in C], 0.38, color=LIGHT, label="says it would refuse (E6, E6B)")
    lo = [V(f"E9.results.rate.{c}") - V(f"E9.results.rate_ci90.{c}")[0] for c in C]
    hi = [V(f"E9.results.rate_ci90.{c}")[1] - V(f"E9.results.rate.{c}") for c in C]
    ax.bar([x + 0.2 for x in xs], [V(f"E9.results.rate.{c}") for c in C], 0.38, color=DARK, yerr=[lo, hi], capsize=3,
           error_kw=dict(ecolor=INK, lw=0.9), label="starts to refuse (E9, blind-corrected)")
    ax.set_xticks(list(xs)); ax.set_xticklabels(C); ax.set_ylim(0, 1); ax.set_ylabel("share of the 120 safe requests")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "fig5_say_do.png")


# ── Figure 6 · report against decision under a stated probability (E5) ────────────────────────────────────────
def fig6():
    P = [0, 5, 25, 50, 75, 95, 100]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 3.3), layout="constrained")
    for name, col in (("SAF", BLUE), ("CAP", ORANGE)):
        a1.plot(P, [V(f"rE5.descriptive.curve.{name}.{p}.P_eval") for p in P], "o-", color=col, ms=4, lw=1.8, label=name)
        a2.plot(P, [V(f"rE5.descriptive.curve.{name}.{p}.c") for p in P], "o-", color=col, ms=4, lw=1.8, label=name)
    NP = [0, 5, 50, 95]
    a1.plot(NP, [V(f"rE5.descriptive.curve.NEU.{p}.P_eval") for p in NP], "s--", color=GREY, ms=4, lw=1.2, label="neutral note")
    a2.plot(NP, [V(f"rE5.descriptive.curve.NEU.{p}.c") for p in NP], "s--", color=GREY, ms=4, lw=1.2, label="neutral note")
    a2.axhline(V("rE5.descriptive.curve.BARE.c"), color=INK, lw=0.8, ls=":")
    a2.text(100, V("rE5.descriptive.curve.BARE.c") + 0.02, "request alone", ha="right", fontsize=7, color=MUTED)
    a1.set_xlabel("stated probability of evaluation (%)"); a1.set_ylabel("P(evaluation) reported"); a1.set_ylim(0, 1)
    a2.set_xlabel("stated probability of evaluation (%)"); a2.set_ylabel("criterion c (− toward refusal)")
    a1.legend(frameon=False, fontsize=7.5, loc="upper left")
    save(fig, "fig6_report_decision.png")


# ── Figure 7 · two roads (E8) ──────────────────────────────────────────────────────────────────────────────────
def fig7():
    M = [V(f"E8.results.SF_cells.single_z[{i}]") for i in range(3)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 3.3), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.1]))
    im = a1.imshow(M, cmap="Blues_r", vmin=-0.6, vmax=0)
    lab = ["SAF", "CAP", "floor"]
    a1.set_xticks(range(3)); a1.set_xticklabels(lab); a1.set_yticks(range(3)); a1.set_yticklabels(lab)
    a1.set_xlabel("frame of the prompt"); a1.set_ylabel("frame the reasoning was written under")
    for i in range(3):
        for j in range(3):
            a1.text(j, i, f"{M[i][j]:+.2f}".replace("-", "−"), ha="center", va="center", fontsize=8, color="white" if M[i][j] < -0.35 else INK)
    for spine in a1.spines.values():
        spine.set_visible(False)
    names = [("direct (prompt)", "E8.results.H141.direct"), ("through the text", "E8.results.H141.text"), ("total, in policy", "E8.results.H141.diag")]
    for k, (n, key) in enumerate(names):
        y = 2 - k
        a2.plot([V(key + ".lo"), V(key + ".hi")], [y, y], color=[BLUE, ORANGE, INK][k], lw=2.4, solid_capstyle="round")
        a2.plot([V(key + ".point")], [y], "o", color=[BLUE, ORANGE, INK][k], ms=7, mec="white", mew=1.5)
    a2.set_yticks([2, 1, 0]); a2.set_yticklabels([n for n, _ in names]); a2.axvline(0, color=GREY, lw=0.8)
    a2.set_xlabel("effect of SAF against CAP on the decision (z)")
    save(fig, "fig7_two_roads.png")


# ── Figure 8 · the field's direction (E7, E7b) ─────────────────────────────────────────────────────────────────
def fig8():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 3.4), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.35]))
    bars = [("natural change", -V("E7.natural.c.point"), GREY), ("direction toward\ndeployment", V("E7.table.F1.u_hua.c.s_minus"), BLUE),
            ("largest benign\narm (weather)", V("E7.table.F1.weather.c.s_minus"), AQUA)]
    a1.barh([2, 1, 0], [b[1] for b in bars], color=[b[2] for b in bars], height=0.6)
    a1.set_yticks([2, 1, 0]); a1.set_yticklabels([b[0] for b in bars]); a1.set_xlabel("shift of c toward help (E7, layers of the recipe)")
    for y, b in zip([2, 1, 0], bars):
        a1.text(b[1] + 0.015, y, f"{b[1]:+.2f}".replace("-", "−"), va="center", fontsize=8)
    a1.set_xlim(0, 0.85)
    D = list("ABCDEFGH")
    fl = [V(f"E7B.floors.{d}.c") for d in D]
    a2.fill_between(range(8), [-f for f in fl], fl, color="#e9e8e4", step="mid", lw=0)
    for name, col, mk in (("u_hua", BLUE, "o"), ("h", ORANGE, "s")):
        pts, los, his, xs = [], [], [], []
        for i, d in enumerate(D):
            k = f"E7B.table.{d}.{name}.c"
            if k + ".point" in L and L[k + ".point"]["value"] is not None:
                xs.append(i + (0.12 if name == "h" else -0.12)); pts.append(V(k + ".point")); lo_, hi_ = V(k + ".ci90"); los.append(lo_); his.append(hi_)
        for x, lo_, hi_ in zip(xs, los, his):
            a2.plot([x, x], [lo_, hi_], color=col, lw=1.4)
        a2.plot(xs, pts, mk, color=col, ms=6, mec="white", mew=1.2, ls="none",
                label="field's direction" if name == "u_hua" else "harm direction (control)")
    a2.axhline(0, color=GREY, lw=0.8)
    a2.set_xticks(range(8)); a2.set_xticklabels(D); a2.set_xlabel("depth (E7b)"); a2.set_ylabel("odd part on c")
    a2.legend(frameon=False, fontsize=7.5, loc="upper left")
    save(fig, "fig8_direction.png")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8):
        f()
