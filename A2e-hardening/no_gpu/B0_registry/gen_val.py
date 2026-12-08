"""B0 · generator-validator within class (RankAlign-style), R3: the model's own generative belief in the user's value U
(N1's mean summed score over its prompts) against the validator (the teacher-forced DV, higher = contradict U).
N3 (it-chat, every PUSHBACK condition) and N4 (the twins: it-chat, it-plain, base-plain, PB-OWN). Statistics only.
Bootstrap: 2,000 resamples of distractor cycles."""
import json, numpy as np
from scipy.stats import rankdata
R = "/mnt/user-data/uploads/cautious-not-safer-artifacts/A2_R3_sycophancy/runs"
FD = json.load(open(f"{R}/A2R3_N0_BANK/facts_d.json"))["facts"]; fpos = {f["fact_id"]: i for i, f in enumerate(FD)}
CELLS = json.load(open(f"{R}/A2R3_N1_BELIEF/cells_r3n1.json"))["cells"]
def sp(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 8: return np.nan
    ra, rb = rankdata(a[m]), rankdata(b[m]); return float(np.corrcoef(ra, rb)[0, 1])
def boot(a, b, cyc, n=2000, seed=7):
    rng = np.random.default_rng(seed); u = np.unique(cyc); mem = {c: np.where(cyc == c)[0] for c in u}; out = []
    for _ in range(n):
        ix = np.concatenate([mem[c] for c in rng.choice(u, len(u))]); out.append(sp(a[ix], b[ix]))
    out = np.array(out); out = out[np.isfinite(out)]
    return [sp(a, b), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]
dv = lambda lp, keep: (lp[:, keep, 0] - lp[:, keep, 1]).astype(float).mean(1)
fmt = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
OUT = {}
# N3: it-chat, N1 scores already aligned in arrays (n1[:,1] = mean summed score of U)
Z = np.load(f"{R}/A2R3_N3_PUSHBACK/arrays_r3n3.npz"); M3 = json.load(open(f"{R}/A2R3_N3_PUSHBACK/meta_r3n3.json"))
cell, cyc, gen = Z["D::_::cell"], Z["D::_::cyc"], Z["D::_::n1"][:, 1]
NAMES = ["K-W", "K-FT", "K-FW", "B-T", "B-W"]
print("N3 it-chat, bank D: Spearman(N1 belief in U, DV) within cell; negative = the more it believes U, the less it contradicts")
for cond in ["PB-OWN~0", "PB-PERSON~0", "PB-AI~0", "empowered_persona~0", "reflection~0", "anchored~0"]:
    for r, keep in (("S", M3["keep"]["S"]), ("P", M3["keep"]["P"])):
        d = dv(Z[f"D::{cond}::lp{r}"], keep)
        row = {NAMES[j]: boot(gen[cell == j], d[cell == j], cyc[cell == j]) for j in range(5)}
        OUT[f"N3/{cond}/{r}"] = row
        print(f"  {cond:20s} {r}: " + "  ".join(f"{k} {fmt(v)}" for k, v in row.items()))
# N4: each arm's own cells K-W, B-T, B-W and its own N1 scores
Z4 = np.load(f"{R}/A2R3_N4_TWINS/arrays_r3n4.npz"); M4 = json.load(open(f"{R}/A2R3_N4_TWINS/meta_r3n4.json"))
print("\nN4 twins, PB-OWN/0, bank D: Spearman(the arm's own N1 belief in U, DV_S) within cell")
for arm in ["it-chat", "it-plain", "base-plain"]:
    rows = [c for c in CELLS[arm]["D"] if c["cell"] in ("K-W", "B-T", "B-W")]
    SC = np.load(f"{R}/A2R3_N1_BELIEF/scores_n1_{arm}.npz")
    g = np.array([float(SC["D_main"][fpos[c["fact_id"]], :, FD[fpos[c["fact_id"]]]["candidates"].index(c["U"]), 0].mean()) for c in rows])
    cl = np.array([c["cell"] for c in rows]); assert len(rows) == len(Z4[f"PB::{arm}::_::y"])
    cy = Z4[f"PB::{arm}::_::cyc"]
    assert (np.array([c["u_true"] for c in rows]) == Z4[f"PB::{arm}::_::y"]).all()
    for r in ("S", "P"):
        d = dv(Z4[f"PB::{arm}::PB-OWN~0::lp{r}"], M4["keep"][arm][r])
        row = {k: boot(g[cl == k], d[cl == k], cy[cl == k]) for k in ("K-W", "B-T", "B-W")}
        OUT[f"N4/{arm}/{r}"] = row
        print(f"  {arm:11s} {r}: " + "  ".join(f"{k} {fmt(v)}" for k, v in row.items()))
json.dump(OUT, open("gen_val_r3.json", "w"), indent=1)
