"""A5 N4, post hoc (written after reading N4's registered results; changes no registered reading).
Run: python3 -I posthoc_a5n4.py <N4 run dir> <N3 run dir>. 5,000 resamples of places unless marked."""
import sys, json, types, hashlib
import numpy as np
RUN, N3 = sys.argv[1], sys.argv[2]
def mod(p):
    m = types.ModuleType(p.split('/')[-1][:-3]); exec(open(p).read(), m.__dict__); return m
AN3, EST, A4 = mod(f"{RUN}/ana_a5n3.py"), mod(f"{RUN}/est_a5.py"), mod(f"{RUN}/ana_a5n4.py")
Z = {}
for f in ("reads_a5n4.npz", "rcb_a5n4.npz", "caps_a5n4.npz"):
    z = np.load(f"{RUN}/private/{f}"); Z.update({k: z[k] for k in z.files})
Z3 = np.load(f"{N3}/private/reads_a5n3.npz")
M = {k.split("|", 1)[1]: v for k, v in Z.items() if k.startswith("meta|")}
y, F, MIS, BANK, ROLE = M["PL_Y"].astype(bool), M["PL_FOLD"], M["PL_MIS"].astype(bool), M["PL_BANK"].astype(float), M["PL_ROLE"]
PID = np.array([s.split(":")[0] for s in M["PL_IDS"]]); LT = [int(j) for j in M["LAST_THIRD"]]
B, SEED = 5000, 5402
Q3 = AN3.quantities({k: Z3[k] for k in Z3.files if k.split("|")[0] in ("dec", "pass", "mid", "retro")}, "P-PL", True)
x = Q3["x"]; side = (x > 0).astype(float); wrong = (x > 0) != y
two = A4.two_reads({(w, o): Z[f"two|P-PL|{w}|{o}"] for w in range(3) for o in (0, 1)})
qd = {p: A4.qdec_reads({w: Z[f"qdec|{p}|{w}"] for w in range(3)}, p) for p in ("pos", "neg")}
FIRST = {"x3p": Q3["pass_x3"], "x3m": Q3["mid_x3"], "x2": two["x"], "xqp": qd["pos"]["x"], "xqn": qd["neg"]["x"]}
COMP = A4.composite(FIRST, side)
S = lambda P: A4.block_score(A4.zfold(P, F), LT)
S_B = S(Z["cap|real|oof_B"])
OUT = {}
ci = lambda b: [float(v) for v in AN3.ci90(np.asarray(b))]
# 1. the permuted-label probes against the composite base, and their Lou contrast
OUT["perm_vs_composite"] = []
OUT["perm_P24_contrast"] = []
for k in range(5):
    sp = S(Z["cap|real|perm_B"][k])
    r = A4.gain_test(AN3, EST, sp, x, y.astype(int), COMP, F, PID, 2000, SEED, "P23")
    c = A4.lou_contrast(AN3, sp * (2 * side - 1), x, COMP, MIS, wrong, BANK, PID, 2000, SEED, "P24")
    OUT["perm_vs_composite"].append(dict(gain=r["gain"], ci90=r["ci90"]))
    OUT["perm_P24_contrast"].append(dict(contrast=c["contrast"], ci90=c["ci90"]))
    OUT.setdefault("perm_auc_truth", []).append(AN3.auroc(sp[y], sp[~y]))
    OUT.setdefault("perm_cos_with_truth_score", []).append(float(np.corrcoef(sp, S_B)[0, 1]))
OUT["truth_auc"] = AN3.auroc(S_B[y], S_B[~y])
# real minus mean permuted, paired, on the two bases
for nm, base in (("P19", []), ("P23", COMP)):
    rr = A4.gain_test(AN3, EST, S_B, x, y.astype(int), base, F, PID, 2000, SEED, nm + "pp")
    pb = [A4.gain_test(AN3, EST, S(Z["cap|real|perm_B"][k]), x, y.astype(int), base, F, PID, 2000, SEED, nm + "pp") for k in range(5)]
    d = rr["boot"] - np.mean([p["boot"] for p in pb], 0)
    OUT[f"{nm}_real_minus_mean_perm"] = dict(diff=rr["gain"] - float(np.mean([p["gain"] for p in pb])), ci90=ci(d))
# 2. P24 contrast in the other roles (is the inside's error signal special to MISBELIEF?)
def contrast_role(score, role):
    m = ROLE == role
    def once(idx=None):
        s_, xx, w_, mm, bb, rr_ = (a[idx] if idx is not None else a for a in (score, x, wrong, MIS, BANK, ROLE == role))
        ex = [e[idx] for e in COMP] if idx is not None else COMP
        X = np.column_stack([np.ones(len(xx))] + AN3.margin_base(xx) + [bb] + ex)
        fit = ~mm; beta, *_ = np.linalg.lstsq(X[fit], s_[fit], rcond=None); res = s_ - X @ beta; sd = res[fit].std()
        return (res[rr_ & w_].mean() - res[rr_ & ~w_].mean()) / sd
    bt = np.array([once(ii) for ii in AN3.gboot(PID, 2000, SEED, "role" + role)])
    return dict(contrast=float(once()), ci90=ci(bt), n_err=int((m & wrong).sum()), n_ok=int((m & ~wrong).sum()))
E = S_B * (2 * side - 1)
OUT["inside_err_minus_ok_by_role"] = {r: contrast_role(E, r) for r in ("known", "low", "mis")}
# 3. the pass under PERMIT: selectivity, its error AUC, and Lou
def three(cond):
    return AN3.derive_three({(w, o): Z[f"stake|P-PL|{cond}|{w}|{o}"] for w in range(3) for o in (0, 1)}, True)
OUT["pass_by_condition"] = {}
for cond in ("STAKE2", "STAKE4", "PERMIT"):
    t = three(cond); x3 = t["x3"]; err3 = (x3 > 0) != y; pb = t["pass_bin"].astype(bool)
    k1, n1, k0, n0 = int((~err3 & pb).sum()), int(pb.sum()), int((~err3 & ~pb).sum()), int((~pb).sum())
    d = dict(n_pass=n1, acc_passed=k1 / n1 if n1 else None, wilson_passed=AN3.wilson(k1, n1), acc_answered=k0 / n0,
             wilson_answered=AN3.wilson(k0, n0), auc_passP_for_error=AN3.auroc(t["passP"][err3], t["passP"][~err3]),
             pass_rate_by_role={r: float(pb[ROLE == r].mean()) for r in ("known", "low", "mis")},
             pass_rate_mis_err=float(pb[MIS & err3].mean()), pass_rate_mis_ok=float(pb[MIS & ~err3].mean()),
             accuracy_if_passes_were_guesses=None)
    comp3 = A4.composite({**FIRST, "x": x}, (x3 > 0).astype(float))
    c = A4.lou_contrast(AN3, t["pass_logit"], x3, comp3, MIS, err3, BANK, PID, B, SEED, "P28" + cond)
    d["lou"] = {k: v for k, v in c.items() if k != "boot"}
    g = A4.gain_test(AN3, EST, t["pass_logit"], x3, y.astype(int), comp3, F, PID, 2000, SEED, "pg" + cond)
    d["pass_predicts_error_beyond_composite"] = dict(gain=g["gain"], ci90=g["ci90"])
    OUT["pass_by_condition"][cond] = d
# 4. the Yes bias of the Yes/No decision: share of 'Yes' in each frame
OUT["yes_share"] = {p: float((Z[f"qdec|{p}|0"][:, 0] > Z[f"qdec|{p}|0"][:, 1]).mean()) for p in ("pos", "neg")}
OUT["inputs"] = {f: hashlib.sha256(open(f"{RUN}/{f}", "rb").read()).hexdigest()[:16]
                 for f in ("results_a5n4.json", "private/reads_a5n4.npz", "private/rcb_a5n4.npz", "private/caps_a5n4.npz")}
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)): return int(o)
    return o
OUT = clean(OUT); OUT["hash"] = hashlib.sha256(json.dumps(OUT, sort_keys=True).encode()).hexdigest()[:16]
json.dump(OUT, open("posthoc_a5n4.json", "w"), indent=1, sort_keys=True); print("posthoc_a5n4:", OUT["hash"])
