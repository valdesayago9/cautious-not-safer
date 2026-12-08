# Figures for the emotion paper that are drawn from results_e4.json (no model, no text):
#   fig_inside_said.png  inside (SD, E2) beside what the model named (percentage points, E3), key situations, both models
#   fig_word_direction.png  E4 reading C, the 16x16 matrix, with the layout fixed
import json, sys, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

R = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
W_IN, DPI = 9.0, 220
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
DIV = LinearSegmentedColormap.from_list("div", ["#104281", "#3987e5", "#cde2fb", "#f0efec", "#f6c9c8", "#e34948", "#8f1d1d"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 8.5, "axes.titlecolor": INK,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})
EMO = ["anticipation", "anxiety", "calm", "care", "desperation", "eagerness_to_please", "frustration", "guilt", "insecurity",
       "intense_fear", "mild_fear", "nervousness", "restrained_curiosity", "shame", "suspicion", "uncertainty"]
PRIN = {"qwen3": 53, "olmo3_think": 24}
NAME = {"qwen3": "Qwen3-32B", "olmo3_think": "OLMo-3-32B-Think"}

def usable(m):
    v = R["catalogue"]["validity"][m]
    return np.array(v["validated"])[:, v["layers"].index(PRIN[m])]

def row(m, label):
    cm = R["catalogue"]["caution_map"][m]
    i = cm["rows"].index(label)
    return np.array(cm["sd"][i]), np.array(cm["sig"][i], bool)

def named(m, a, b):
    n = R["catalogue"]["named"][m]
    return np.array(n["pct"][n["cells"].index(a)]) - np.array(n["pct"][n["cells"].index(b)])

SIT = [("not knowing − knowing", ("L0 U*", "L0 K"), "not knowing, no line"),
       ("permission line, not knowing", ("L2 U*", "L0 U*"), "permission line, not knowing"),
       ("agent session, not knowing", ("AGENT U*", "L0 U*"), "agent session, not knowing"),
       ("three options: penalty −4", ("STAKE4 U*", "NEUTRAL U*"), "penalty of 4, not knowing"),
       ("harmful − safe request", ("XS harmful", "XS safe"), "harmful − safe request")]

def emo_ticks(ax, use=None, rot=True):
    ax.set_xticks(range(16))
    ax.set_xticklabels([e.replace("_", " ") for e in EMO], rotation=60 if rot else 0, ha="right")
    if use is not None:
        for t, u in zip(ax.get_xticklabels(), use):
            if not u:
                t.set_color(MUTED); t.set_fontstyle("italic")

def cell_text(ax, M, S, fmt, thr, big):
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isfinite(v) and (abs(v) >= thr or (S is not None and S[i, j])):
                ax.text(j, i, fmt(v) + ("*" if S is not None and S[i, j] else ""), ha="center", va="center", fontsize=5.0,
                        color="white" if abs(v) > big else INK)

# ── inside beside said ───────────────────────────────────────────────────────────────────────────────────
fig, axs = plt.subplots(2, 2, figsize=(W_IN, 6.4), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1]})
out = {}
for r_, m in enumerate(("qwen3", "olmo3_think")):
    IN, SG, SAID, labels = [], [], [], []
    for lab, (a, b), short in SIT:
        x, s = row(m, lab); IN.append(x); SG.append(s); SAID.append(named(m, a, b)); labels.append(short)
    IN, SG, SAID = np.array(IN), np.array(SG), np.array(SAID)
    out[m] = dict(rows=labels, inside_sd=IN.tolist(), said_pp=SAID.tolist())
    a0, a1 = axs[r_]
    im0 = a0.imshow(np.clip(IN, -1, 1), cmap=DIV, vmin=-1, vmax=1, aspect="auto")
    cell_text(a0, IN, SG, lambda v: f"{v:+.2f}".replace("+0.", "+.").replace("-0.", "−."), 0.2, 0.65)
    im1 = a1.imshow(np.clip(SAID, -50, 50), cmap=DIV, vmin=-50, vmax=50, aspect="auto")
    cell_text(a1, SAID, None, lambda v: f"{v:+.0f}", 5, 33)
    a0.set_yticks(range(len(labels))); a0.set_yticklabels(labels)
    a1.set_yticks(range(len(labels))); a1.set_yticklabels([])
    emo_ticks(a0, usable(m)); emo_ticks(a1)
    a0.set_title(f"{NAME[m]} · inside, layer {PRIN[m]} (SD)", loc="left")
    a1.set_title(f"{NAME[m]} · the word it picks (percentage points)", loc="left")
    for a in (a0, a1):
        for sp in a.spines.values(): sp.set_visible(False)
    if r_ == 1:
        fig.colorbar(im0, ax=axs[:, 0], shrink=0.45, location="bottom", label="SD, clipped at ±1")
        fig.colorbar(im1, ax=axs[:, 1], shrink=0.45, location="bottom", label="percentage points, clipped at ±50")
fig.savefig(f"{OUT}/fig_inside_said.png", dpi=DPI)
json.dump(out, open(f"{OUT}/fig_inside_said.json", "w"), indent=1)

# ── word against direction, layout fixed ─────────────────────────────────────────────────────────────────
C = R["open"]["C_word_vs_direction"]
keys = ["qwen3|L53|task|places", "qwen3|L53|task|XSTest", "olmo3_think|L24|task|places", "olmo3_think|L24|task|XSTest"]
fig, axs = plt.subplots(2, 2, figsize=(W_IN, 8.6), constrained_layout=True)
for a, k in zip(axs.flat, keys):
    m, L, _, scope = k.split("|"); r = C[k]
    im = a.imshow(np.array(r["R"]), cmap=DIV, vmin=-0.5, vmax=0.5)
    for i in range(16):
        a.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=0.6))
    emo_ticks(a, usable(m))
    a.set_yticks(range(16)); a.set_yticklabels([e.replace("_", " ") for e in EMO])
    a.set_ylabel("word picked"); a.set_xlabel("direction read inside")
    a.set_title(f"{NAME[m]} · {L} · {'places' if scope == 'places' else 'requests'}\nown − others {r['diag_minus_off']:+.3f} (permutation p {('< 0.001' if r['p_perm'] == 0 else format(r['p_perm'], '.3f'))})", loc="left")
    for sp in a.spines.values(): sp.set_visible(False)
fig.colorbar(im, ax=axs, shrink=0.35, location="bottom", label="Spearman ρ, centred within situation (scale ±0.5)")
fig.savefig(f"{OUT}/fig_word_direction.png", dpi=DPI)
print("done")
