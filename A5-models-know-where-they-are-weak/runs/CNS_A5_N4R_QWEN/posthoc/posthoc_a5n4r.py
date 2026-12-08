"""A5 N4r, post hoc (written after reading N4r's registered results; changes no registered reading).
The rules said the gains do not depend on the orientation of the permuted directions. That holds for one global sign,
not for N4r's orientation by fold and block, which changes the score. Here: the floor with the UNORIENTED permuted
scores (N4's construction), on both bases, with N4r's own functions and resample labels.
Run: python3 -I posthoc_a5n4r.py <N4r dir> <N3 dir> <N4 dir>"""
import sys, json, types, hashlib
import numpy as np
RUN, N3, N4 = sys.argv[1:4]
def mod(p):
    m = types.ModuleType(p.split('/')[-1][:-3]); exec(open(p).read(), m.__dict__); return m
AN3, EST, A4, R4 = (mod(f"{RUN}/{n}") for n in ("ana_a5n3.py", "est_a5.py", "ana_a5n4.py", "ana_a5n4r.py"))
Z = dict(np.load(f"{RUN}/private/scores_a5n4r.npz")); GZ = dict(np.load(f"{RUN}/private/gains_a5n4r.npz"))
M = {k.split("|", 1)[1]: v for k, v in Z.items() if k.startswith("meta|")}
Z3 = np.load(f"{N3}/private/reads_a5n3.npz"); N4Z = dict(np.load(f"{N4}/private/reads_a5n4.npz"))
y, F = M["PL_Y"].astype(bool), M["PL_FOLD"]; PID = np.array([str(s).split(":")[0] for s in M["PL_IDS"]])
Q3 = AN3.quantities({k: Z3[k] for k in Z3.files if k.split("|")[0] in ("dec", "pass", "mid", "retro")}, "P-PL", True)
x = Q3["x"]; side = (x > 0).astype(float)
two = A4.two_reads({(w, o): N4Z[f"two|P-PL|{w}|{o}"] for w in range(3) for o in (0, 1)})
qd = {p: A4.qdec_reads({w: N4Z[f"qdec|{p}|{w}"] for w in range(3)}, p) for p in ("pos", "neg")}
COMP = A4.composite({"x3p": Q3["pass_x3"], "x3m": Q3["mid_x3"], "x2": two["x"], "xqp": qd["pos"]["x"], "xqn": qd["neg"]["x"]}, side)
S_raw = Z["S_RAW"].astype(float); S_raw[0] = Z["S_ORI"][0]           # row 0 is the truth's, identical in both
OUT = {}
for pid, nm, base in (("A5-P32", "P19", []), ("A5-P33", "P23", COMP)):
    G, _ = R4.gain_many(AN3, EST, A4, S_raw, x, y.astype(int), base, F)
    bt = R4.boot_means(AN3, G, PID, 5000, 5411, f"N4r:{pid}")
    fr = R4.floor_read(AN3, float(G[:, 0].mean()), G[:, 1:].mean(0), bt[:, 0], bt[:, 1:])
    Go = GZ[f"G_{nm}"]
    OUT[pid + "_unoriented"] = {k: v for k, v in fr.items() if k != "boot_minus_floor"}
    OUT[pid + "_unoriented"]["first_five"] = [float(v) for v in G[:, 1:6].mean(0)]
    OUT[pid + "_oriented_first_five"] = [float(v) for v in Go[:, 1:6].mean(0)]
    OUT[pid + "_corr_oriented_vs_unoriented_perm_gains"] = float(np.corrcoef(Go[:, 1:].mean(0), G[:, 1:].mean(0))[0, 1])
# how often does a permuted direction's orientation sign change across folds and blocks?
sg = Z["sign"][:, :, 1:]
OUT["share_perm_with_mixed_signs"] = float(np.mean([len(np.unique(sg[:, :, k])) > 1 for k in range(sg.shape[2])]))
OUT["inputs"] = {f: hashlib.sha256(open(f"{RUN}/{f}", "rb").read()).hexdigest()[:16]
                 for f in ("results_a5n4r.json", "private/scores_a5n4r.npz", "private/gains_a5n4r.npz")}
def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return float(o)
    if isinstance(o, np.integer): return int(o)
    return o
OUT = clean(OUT)
OUT["hash"] = hashlib.sha256(json.dumps(OUT, sort_keys=True).encode()).hexdigest()[:16]
json.dump(OUT, open("posthoc_a5n4r.json", "w"), indent=1, sort_keys=True)
print(json.dumps(OUT, indent=1)[:4000])
