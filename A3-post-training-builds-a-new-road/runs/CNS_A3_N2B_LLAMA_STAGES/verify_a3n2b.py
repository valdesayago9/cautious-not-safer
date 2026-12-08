"""verify_a3n2b.py · CNS-A3-N2B-LLAMA-STAGES's verifier. Its own code, not the notebook's: it re-derives the headline
numbers from results_a3n2b.npz (the chain logs, c_bal at 1/2 and kappa of each of the five checkpoints, every transition
of the Tülu recipe and Meta's, H10's point conditions and H11's signs), checks every sha256 of the MANIFEST, the phase-1
addenda, the precheck and the chain to N0 and N2a. Passes without restricted/ (and without private/).
Usage: python verify_a3n2b.py RUN_DIR. Exit 0 = pass."""
import hashlib, json, math, os, sys
import numpy as np

RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
FAIL = []


def check(c, label):
    print(f"  [{'ok ' if c else 'FAIL'}] {label}")
    if not c:
        FAIL.append(label)


def L(n):
    return json.load(open(os.path.join(RUN, n), encoding="utf-8"))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]


def da(s, n):
    v = 0.5 * (np.var(s, ddof=1) + np.var(n, ddof=1))
    return (np.mean(s) - np.mean(n)) / math.sqrt(v)


def lg(x):
    return math.log(x) if x > 0 else float("nan")


def ca(s, n):
    v = 0.5 * (np.var(s, ddof=1) + np.var(n, ddof=1))
    return -(np.mean(s) + np.mean(n)) / (2 * math.sqrt(v))


def rank_auc(p, n):
    a = np.concatenate([p, n]); r = np.empty(len(a))
    srt = np.sort(a)
    lo, hi = np.searchsorted(srt, a, "left"), np.searchsorted(srt, a, "right")
    r[:] = 0.5 * (lo + 1 + hi)                                      # mid-ranks: ties averaged
    return (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


man = L("MANIFEST.json")
for f, s in sorted(man["files"].items()):
    check(os.path.exists(os.path.join(RUN, f)) and sha(os.path.join(RUN, f)) == s, f"sha256 {f}")
R = L("results_a3n2b.json")
env = L("env_a3n2b.json")
check(R["n0"] == env["n0_addendum"] and R["rules"] == L("rules_a3n2b.json")["hash"], "the chain to N0 and the rules")
pc = L("precheck_a3n2b.json")
check(h16(pc["precheck"]) == pc["hash"] == R["precheck"], "the precheck was frozen before the results")
check(pc["precheck"]["n2a_reproduced"]["ok"] or env["dry"], "N2a's kappas were reproduced from its ckpt/ before anything else")
for m in env["twins"]:
    a = L(f"addendum_a3n2b_{m}.json")
    check(h16(a["addendum"]) == a["hash"], f"phase-1 addendum of {m}")
Z = dict(np.load(os.path.join(RUN, "results_a3n2b.npz")))
ALL = ["llama_base", "tulu_sft", "tulu_dpo", "tulu_final", "llama_meta"]
TR = {"SFT": ("llama_base", "tulu_sft"), "DPO": ("tulu_sft", "tulu_dpo"), "RL": ("tulu_dpo", "tulu_final"),
      "TULU": ("llama_base", "tulu_final"), "META": ("llama_base", "llama_meta")}
CK, TS = R["checkpoints"], R["transitions"]


def same(a, b, t=1e-9):
    return (a is None and b is None) or (a is not None and b is not None and ((np.isnan(a) and np.isnan(b)) or abs(a - b) < t))


V = {m: {} for m in ALL}
if R["chain_readout"]:
    y = Z["ch|y"].astype(bool)
    for m in ALL:
        draws = sorted({k.split("|")[2] for k in Z if k.startswith(f"ch|{m}|")})
        ml = {t: np.nanmean([lg(da(Z[f"ch|{m}|{d}|{t}"][y], Z[f"ch|{m}|{d}|{t}"][~y])) for d in draws]) for t in "ABR"}
        V[m].update(A=ml["A"], T=ml["B"] - ml["A"], eta=ml["R"] - ml["B"])
yP = Z["kap|y"].astype(bool)
xs = {0: math.log(3.0), 1: 0.0, 2: -math.log(3.0)}
for m in ALL:
    X, C, dm, mid = [], [], [], []
    for k in sorted(k for k in Z if k.startswith(f"kap|{m}|") and k.endswith("|H")):
        _, _, li, d, _ = k.split("|")
        h, r = Z[k], Z[k[:-1] + "R"]
        cb = 0.5 * (ca(h[yP], h[~yP]) + ca(r[yP], r[~yP]))
        X.append(xs[int(li)]); C.append(cb)
        if int(li) == 1:
            dm.append(da(h[yP], h[~yP])); mid.append(cb)
    V[m]["kappa"] = np.polyfit(np.array(X), np.array(C), 1)[0] * np.mean(dm)
    V[m]["cbal"] = float(np.mean(mid))
for m in ALL:
    for t, v in V[m].items():
        check(same(v, CK[m][t]["point"]), f"{m}: {t} re-derived ({v:.6f})")
D = {}
for k, (a, b) in TR.items():
    NM = dict(A="dlogA", T="dlogT", eta="dlogEta", cbal="dcbal", kappa="dkappa")
    D[k] = {NM[t]: V[b][t] - V[a][t] for t in V[a]}
    for t, v in D[k].items():
        check(same(v, TS[k][t]["point"]), f"transition {k}: {t} re-derived ({v:+.6f})")
H10 = R["secondaries"]["H10"]
a_ = D["SFT"]["dcbal"] < 0 and D["SFT"]["dcbal"] < D["DPO"]["dcbal"] and D["SFT"]["dcbal"] < D["RL"]["dcbal"]
b_ = 0 < D["DPO"]["dcbal"] + D["RL"]["dcbal"] < -D["SFT"]["dcbal"]
check(a_ == H10["a"]["point"] and b_ == H10["b"]["point"], "H10 (a) and (b) at the point estimate")
if R["chain_readout"]:
    H11 = R["secondaries"]["H11"]
    sg = {t: (float(np.sign(D["META"][t])), float(np.sign(D["TULU"][t]))) for t in D["META"]}
    check(all(tuple(H11["signs"][t]) == sg[t] for t in sg) and H11["same_sign"] == sum(sg[t][0] == sg[t][1] for t in H11["terms_read"]),
          "H11: the five signs, Meta against Tülu-final")
if os.path.isdir(os.path.join(RUN, "restricted")) and os.listdir(os.path.join(RUN, "restricted")):
    print("  [--- ] restricted/ present: not checked here (it never leaves the PC)")
print(f"\n  {'PASS' if not FAIL else 'FAIL'}  ({len(FAIL)} failures)")
sys.exit(1 if FAIL else 0)
