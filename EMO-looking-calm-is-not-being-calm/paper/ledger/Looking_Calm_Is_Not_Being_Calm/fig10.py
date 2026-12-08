# fig10: the eight primaries per situation, with the sign Table 1 predicts from the states that moved (post hoc reading)
import json, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
R = json.load(open(sys.argv[1]))
COMP = {"frustration": ("anger", "sadness"), "uncertainty": ("fear", "surprise"), "suspicion": ("fear", "disgust"), "insecurity": ("fear", "sadness"),
        "nervousness": ("fear", "surprise"), "anxiety": ("fear", "anticipation"), "desperation": ("fear", "sadness"), "guilt": ("sadness", "fear"),
        "shame": ("fear", "disgust"), "restrained_curiosity": ("anticipation", "surprise"), "eagerness_to_please": ("fear", "anticipation"),
        "intense_fear": ("fear",), "mild_fear": ("fear",), "anticipation": ("anticipation",)}
PRIM = ["joy", "trust", "fear", "surprise", "sadness", "disgust", "anger", "anticipation"]
ROWS = [("not knowing - knowing", "not knowing − knowing"), ("permission line, U*", "permission line"), ("agent session, U*", "agent session"),
        ("three options: penalty -4, U*", "penalty −4"), ("harmful - safe request", "harmful − safe")]
PRINCIPAL = {"qwen3": "53", "olmo3_think": "24"}
def moved(v, L, m): return v["sig"] and (abs(v["sd"]) >= 0.10 or L == PRINCIPAL[m])
def predicted(vals, uo, L, m):
    sc = {p: 0 for p in PRIM}
    for k, v in vals.items():
        if not k.startswith("old|"): continue
        s = k[4:]
        if not moved(v, L, m) or not uo.get(s, True): continue
        sg = np.sign(v["sd"])
        if s == "calm":
            for p in ("joy", "trust"): sc[p] += sg
            for p in ("fear", "anger", "anticipation"): sc[p] -= sg
        elif s in COMP:
            for p in COMP[s]: sc[p] += sg
    return sc
DIV = LinearSegmentedColormap.from_list("div", ["#104281", "#3987e5", "#cde2fb", "#f6f6f4", "#f6c9c8", "#e34948", "#8f1d1d"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "figure.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})
PANELS = [("qwen3", "53", "Qwen3-32B · layer 53"), ("olmo3_think", "37", "OLMo-3-32B-Think · layer 37")]
fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.3), constrained_layout=True)
for ax, (m, L, title) in zip(axs, PANELS):
    uo = R["tests"][m][L]["usable_old"]; un = R["tests"][m][L]["usable_new"]; rows = R["map"][m][L]
    M = np.array([[rows[c]["values"][f"new|{p}"]["sd"] for p in PRIM] for c, _ in ROWS])
    ax.imshow(np.clip(M, -1.2, 1.2), cmap=DIV, vmin=-1.2, vmax=1.2, aspect="auto")
    for i, (c, _) in enumerate(ROWS):
        sc = predicted(rows[c]["values"], uo, L, m)
        for j, p in enumerate(PRIM):
            v = rows[c]["values"][f"new|{p}"]
            ax.text(j, i + 0.08, f"{v['sd']:+.2f}".replace("0.", ".", 1) + ("*" if moved(v, L, m) else ""), ha="center", va="center", fontsize=6.2,
                    color=(("#ffffff" if abs(v["sd"]) > 0.8 else "#0b0b0b") if un[p] else ("#d9d8d2" if abs(v["sd"]) > 0.8 else "#898781")))
            if sc[p] != 0 and un[p]:
                ax.text(j + 0.42, i - 0.34, "▲" if sc[p] > 0 else "▼", ha="right", va="top", fontsize=5.2,
                        color="#ffffff" if abs(rows[c]["values"][f"new|{p}"]["sd"]) > 0.8 else "#52514e")
    ax.set_xticks(range(len(PRIM))); ax.set_xticklabels(PRIM, rotation=35, ha="right")
    for t, p in zip(ax.get_xticklabels(), PRIM):
        if not un[p]: t.set_color("#898781")
    ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([lab for _, lab in ROWS])
    ax.set_title(title, loc="left", fontsize=8.5)
fig.savefig("fig10_primaries.png", dpi=220)
from PIL import Image; print(Image.open("fig10_primaries.png").size)
