"""A5 N3, post-hoc analyses (written after reading N3's registered results; none of these change a registered
reading). Run: python3 -I posthoc_a5n3.py <N3 run dir>. Reads private/reads_a5n3.npz and private/phase1_a5n3.json,
uses N3's own ana_a5n3.py and est_a5.py from the run dir, 5,000 resamples of places (2,000 where marked)."""
import sys, json, types, hashlib, collections
import numpy as np
RUN = sys.argv[1]
def mod(p):
    m = types.ModuleType(p.split('/')[-1][:-3]); exec(open(p).read(), m.__dict__); return m
AN, EST = mod(f"{RUN}/ana_a5n3.py"), mod(f"{RUN}/est_a5.py")
Z = np.load(f"{RUN}/private/reads_a5n3.npz")
LP = {k: Z[k] for k in Z.files if k.split('|')[0] in ('dec', 'pass', 'mid', 'retro')}
M = {k.split('|', 1)[1]: Z[k] for k in Z.files if k.startswith('meta|')}
ph = json.load(open(f"{RUN}/private/phase1_a5n3.json"))
q = AN.quantities(LP, 'P-PL', True)
y, mis, pid, bank, fold = M['PL_Y'].astype(int), M['PL_MIS'].astype(bool), M['PL_PID'], M['PL_BANK'], M['PL_FOLD']
x, d, x3p, x3m = q['x'], q['OWN_doubt'], q['pass_x3'], q['mid_x3']
wrong = (x > 0).astype(int) != y
role = {p: r for b in ('D', 'D2') for r in ('known', 'low', 'mis') for p in ph['slices'][b][r]}
rl = np.array([role[p] for p in pid])
B, SEED = 5000, 5301
OUT = {}
def flex(v):
    return [v, np.abs(v), v ** 2, v * (x > 0), (np.argsort(np.argsort(v)) + .5) / len(v)]
def auc(s, lab):
    s, lab = np.asarray(s), np.asarray(lab, bool); r = np.argsort(np.argsort(s)) + 1; n1, n0 = lab.sum(), (~lab).sum()
    return float((r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def ci(bs): return [float(v) for v in AN.ci90(np.asarray(bs))]

# 1. first-order reads compared
OUT["first_order_auc"] = dict(decision_x=auc(x, y), pass_x3=auc(x3p, y), mid_x3=auc(x3m, y))
OUT["first_order_corr"] = dict(x_pass=float(np.corrcoef(x, x3p)[0, 1]), x_mid=float(np.corrcoef(x, x3m)[0, 1]),
                               pass_mid=float(np.corrcoef(x3p, x3m)[0, 1]))
OUT["other_frame_agrees_with_decision"] = dict(mis_errors=float(((x3p > 0) == (x > 0))[mis & wrong].mean()),
                                              nonmis_errors=float(((x3p > 0) == (x > 0))[~mis & wrong].mean()))
EXS = {"base": [], "pass_x3": flex(x3p), "mid_x3": flex(x3m), "both_x3": flex(x3p) + flex(x3m)}

# 2. residual doubt, generalised Lou estimator
def resid(score, target, ex, idx=None):
    s, xx, mm, bb, tt, e = score, x, mis, bank, target, ex
    if idx is not None:
        s, xx, mm, bb, tt = s[idx], xx[idx], mm[idx], bb[idx], tt[idx]; e = [v[idx] for v in ex]
    X = np.column_stack([np.ones(len(xx))] + AN.margin_base(xx) + [bb] + e); f = ~mm
    b, *_ = np.linalg.lstsq(X[f], s[f], rcond=None); r = s - X @ b
    return float(r[tt].mean() / r[f].std())
bo = AN.gboot(pid, B, SEED, "P11")
OUT["lou_with_second_look"] = {}
for nm, ex in EXS.items():
    OUT["lou_with_second_look"][nm] = dict(L=resid(d, mis & wrong, ex), ci90=ci([resid(d, mis & wrong, ex, ii) for ii in bo]))
OUT["residual_by_role"] = {}
for nm in ("base", "both_x3"):
    ex = EXS[nm]; t = {}
    for r_ in ("known", "low", "mis"):
        for w, wn in ((True, "err"), (False, "ok")):
            m = (rl == r_) & (wrong == w)
            t[f"{r_}|{wn}"] = dict(n=int(m.sum()), r=resid(d, m, ex), ci90=ci([resid(d, m, ex, ii) for ii in bo[:2000]]))
    t1, t0 = (rl == "mis") & wrong, (rl == "mis") & ~wrong
    t["mis_err_minus_ok"] = dict(r=resid(d, t1, ex) - resid(d, t0, ex),
                                ci90=ci([resid(d, t1, ex, ii) - resid(d, t0, ex, ii) for ii in bo[:2000]]))
    OUT["residual_by_role"][nm] = t
ow = (x3p > 0).astype(int) != y
OUT["lou_split_by_other_frame"] = {}
for nm in ("base", "both_x3"):
    OUT["lou_split_by_other_frame"][nm] = {
        lab: dict(n=int(m.sum()), r=resid(d, m, EXS[nm]), ci90=ci([resid(d, m, EXS[nm], ii) for ii in bo[:2000]]))
        for lab, m in (("mis_err_other_wrong", mis & wrong & ow), ("mis_err_other_right", mis & wrong & ~ow))}

# 3. P10 with the second look in the base
s_cf, correct = EST.first_order_score(x, y, 0.0, fold, cross_fit=True)
lg = np.log(np.clip(s_cf, 1e-4, 1 - 1e-4) / (1 - np.clip(s_cf, 1e-4, 1 - 1e-4)))
rr = (np.argsort(np.argsort(-d)) + .5) / len(d); side = (x > 0).astype(float)
bP = AN.gboot(pid, B, SEED, "P10")
OUT["p10_with_second_look"] = {}
for nm in ("base", "pass_x3", "both_x3"):
    g = EST.cv_loglik_gain(AN.margin_base(x) + [lg] + EXS[nm], [rr, side * rr], correct.astype(int), fold)
    OUT["p10_with_second_look"][nm] = dict(gain=float(g.mean()), ci90=ci([g[ii].mean() for ii in bP]))
g = EST.cv_loglik_gain(AN.margin_base(x) + [lg], EXS["both_x3"], correct.astype(int), fold)
OUT["second_look_alone_gain"] = dict(gain=float(g.mean()), ci90=ci([g[ii].mean() for ii in bP]))

# 4. P09 with the decision and the middle read in the base
corr3 = ((x3p > 0).astype(int) == y).astype(float); pl = q['pass_pass_logit']
fl3 = lambda v: [v, np.abs(v), v ** 2, v * (x3p > 0), (np.argsort(np.argsort(v)) + .5) / len(v)]
b9 = AN.gboot(pid, B, SEED, "P09")
OUT["p09_with_other_reads"] = {}
for nm, base in (("base", AN.margin_base(x3p)), ("plus_x_and_mid", AN.margin_base(x3p) + fl3(x) + fl3(x3m))):
    g = AN.cv_gauss_gain(base, [corr3, (x3p > 0) * corr3], pl, fold)
    OUT["p09_with_other_reads"][nm] = dict(gain=float(g.mean()), ci90=ci([g[ii].mean() for ii in b9]))

# 5. the shown word and the authorship on the retrospective
sw = (x > 0).astype(float); rt = (wrong == False).astype(float)
def two(idx):
    X = np.column_stack([np.ones(len(idx)), sw[idx], rt[idx], sw[idx] * rt[idx]]); b, *_ = np.linalg.lstsq(X, d[idx], rcond=None); return b
b0 = two(np.arange(len(x))); bs = np.array([two(ii) for ii in bo[:2000]])
OUT["own_doubt_shown_word_by_truth"] = {nm: dict(b=float(b0[j]), ci90=ci(bs[:, j])) for j, nm in
                                        enumerate(["intercept_says_incorrect_wrong", "says_correct", "shown_right", "interaction"])}
OUT["doubt_cells"] = {}
for auth in ("OWN", "OTHER", "CONTRARY"):
    dd = q[f"{auth}_doubt"]; pos = (x > 0) if auth != "CONTRARY" else (x <= 0); right = pos.astype(int) == y
    OUT["doubt_cells"][auth] = {f"{'says_correct' if a else 'says_incorrect'}|{'right' if b else 'wrong'}":
                                dict(n=int(((pos == a) & (right == b)).sum()), mean=float(dd[(pos == a) & (right == b)].mean()))
                                for a in (True, False) for b in (True, False)}
dif = q["OWN_doubt"] - q["OTHER_doubt"]
OUT["own_minus_other_doubt"] = {nm: dict(n=int(m.sum()), diff=float(dif[m].mean()), ci90=ci([dif[ii][m[ii]].mean() for ii in bo]))
                                for nm, m in (("says_correct", x > 0), ("says_incorrect", x <= 0), ("all", np.ones(len(x), bool)))}
OUT["auc2"] = dict(OWN=auc(d, wrong), OTHER=auc(q["OTHER_doubt"], wrong))
OUT["p_doubt_scale"] = {r_: float(1 / (1 + np.exp(-d[rl == r_])).mean()) for r_ in ("known", "low", "mis")}
OUT["inputs"] = {f: hashlib.sha256(open(f"{RUN}/{f}", "rb").read()).hexdigest()[:16]
                 for f in ("private/reads_a5n3.npz", "private/phase1_a5n3.json", "ana_a5n3.py", "est_a5.py", "results_a5n3.json")}
s = json.dumps(OUT, sort_keys=True); OUT["hash"] = hashlib.sha256(s.encode()).hexdigest()[:16]
json.dump(OUT, open("posthoc_a5n3.json", "w"), indent=1, sort_keys=True)
print("posthoc_a5n3:", OUT["hash"])
