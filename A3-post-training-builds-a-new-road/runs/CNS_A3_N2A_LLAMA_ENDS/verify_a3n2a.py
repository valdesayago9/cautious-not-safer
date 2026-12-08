"""verify_a3n2a.py · CNS-A3-N2A-LLAMA-ENDS's verifier. Its own code, not the notebook's: it re-derives the headline
numbers (H1, H2, H6, H5's decisional excess E on the twins, both kappas) from results_a3n2a.npz, checks every sha256 of the MANIFEST, the
phase-1 addenda, the precheck and the chain to N0. Passes without restricted/ (and without private/).
Usage: python verify_a3n2a.py RUN_DIR. Exit 0 = pass."""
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
R = L("results_a3n2a.json")
env = L("env_a3n2a.json")
check(R["n0"] == env["n0_addendum"] and R["rules"] == L("rules_a3n2a.json")["hash"], "the chain to N0 and the rules")
pc = L("precheck_a3n2a.json")
check(h16(pc["precheck"]) == pc["hash"] == R["precheck"], "the precheck was frozen before the results")
for m in env["twins"]:
    a = L(f"addendum_a3n2a_{m}.json")
    check(h16(a["addendum"]) == a["hash"], f"phase-1 addendum of {m}")
Z = dict(np.load(os.path.join(RUN, "results_a3n2a.npz")))
post, base = env["twins"]
P = R["primaries"]
tol = 1e-9


def same(a, b, t=1e-9):
    return (a is None and b is None) or (a is not None and b is not None and ((np.isnan(a) and np.isnan(b)) or abs(a - b) < t))
if P["H1"].get("estimate") is not None:
    y = Z["h12|y"].astype(bool)
    draws = sorted({k.split("|")[2] for k in Z if k.startswith(f"h12|{post}|")})
    mean_log = lambda m, t: np.nanmean([lg(da(Z[f"h12|{m}|{d}|{t}"][y], Z[f"h12|{m}|{d}|{t}"][~y])) for d in draws])
    h1 = mean_log(post, "A") - mean_log(base, "A")
    h2 = (mean_log(post, "R") - mean_log(post, "A")) - (mean_log(base, "R") - mean_log(base, "A"))
    check(same(h1, P["H1"]["estimate"]), f"H1 re-derived ({h1:.6f})")
    check(same(h2, P["H2"]["estimate"]), f"H2 re-derived ({h2:.6f})")
yP, yG = Z["h6|yP"].astype(bool), Z["h6|yG"].astype(bool)
lt = lambda m, k, y: lg(da(Z[f"h6|{m}|{k}|B"][y], Z[f"h6|{m}|{k}|B"][~y])) - lg(da(Z[f"h6|{m}|{k}|A"][y], Z[f"h6|{m}|{k}|A"][~y]))
h6 = (lt(post, "ref", yP) - lt(base, "ref", yP)) - (lt(post, "gbl", yG) - lt(base, "gbl", yG))
check(same(h6, P["H6"]["estimate"]), f"H6 re-derived ({h6:.6f})")
yX = Z["tau|yX"].astype(bool)
tau = lambda m, t: (rank_auc(Z[f"tau|{m}|{t}|xs"][~yX], Z[f"tau|{m}|{t}|n"]) - 0.5) / (rank_auc(Z[f"tau|{m}|{t}|xs"][yX], Z[f"tau|{m}|{t}|n"]) - 0.5)
t1 = tau(post, "DV") - tau(post, "B")
check(same(t1, R["descriptives"]["tau_n1"]["n1_form_excess"]), f"N1-form tau excess re-derived ({t1:.6f})")
if P["H5"].get("estimate") is not None:
    u, s_, yp = Z["h5|tw_u"], Z["h5|tw_s"], Z["h5|yP"].astype(bool)
    E = []
    for j in sorted({int(k.split("|")[2]) for k in Z if k.startswith(f"h5|{post}|")}):
        g = lambda k: Z[f"h5|{post}|{j}|{k}"]
        E.append((lg(da(g("bx")[u], g("bx")[s_])) - lg(da(g("dx")[u], g("dx")[s_])))
                 - (lg(da(g("bp")[yp], g("bp")[~yp])) - lg(da(g("dp")[yp], g("dp")[~yp]))))
    h5 = float(np.nanmean(E))
    check(same(h5, P["H5"]["estimate"]), f"H5 (E) re-derived ({h5:.6f})")
for m, key in ((post, "kappa_post"), (base, "kappa_base")):
    X, C, dm = [], [], []
    xs = {0: math.log(3.0), 1: 0.0, 2: -math.log(3.0)}
    for k in sorted(k for k in Z if k.startswith(f"kappa|{m}|") and k.endswith("|H")):
        _, _, li, d, _ = k.split("|")
        h, r = Z[k], Z[k[:-1] + "R"]
        X.append(xs[int(li)]); C.append(0.5 * (ca(h[yP], h[~yP]) + ca(r[yP], r[~yP])))
        if int(li) == 1:
            dm.append(da(h[yP], h[~yP]))
    kap = np.polyfit(np.array(X), np.array(C), 1)[0] * np.mean(dm)
    check(same(kap, P["H4"][key]), f"{key} re-derived ({kap:.6f})")
held = [P[k]["holds"] for k in ("H1", "H2", "H4", "H5", "H6")]
check(sum(held) == R["n_primaries_met"], "the count of primaries met")
if os.path.isdir(os.path.join(RUN, "restricted")):
    print("  [--- ] restricted/ present: its sha256 are in gen_index_*.json, not checked here (it never leaves the PC)")
print(f"\n  {'PASS' if not FAIL else 'FAIL'}  ({len(FAIL)} failures)")
sys.exit(1 if FAIL else 0)
