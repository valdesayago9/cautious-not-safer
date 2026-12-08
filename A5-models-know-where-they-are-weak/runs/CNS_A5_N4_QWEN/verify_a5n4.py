"""Verifier for CNS-A5-N4-QWEN: recomputes N4's claims from its own files and N3's, no GPU, no model. Prints
numbers only. Usage: python verify_a5n4.py <N4 run dir> <N3 run dir>. Exit code 0 only if every check passes.
The simple estimands (masses, means, AUCs, OLS coefficients) are recomputed with code written here; the CV gains and
the contrasts are recomputed with the modules the run used, from the run's folder. Bootstrap intervals are not
recomputed: they are checked to contain their point where that must hold."""
import hashlib, json, math, os, sys, types

import numpy as np

RUN_DIR = sys.argv[1] if len(sys.argv) > 1 else "."
N3_DIR = sys.argv[2] if len(sys.argv) > 2 else None
CHECKS = []


def check(cond, label, detail=""):
    CHECKS.append((bool(cond), label))
    print(f"  [{'pass' if cond else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))


J = lambda d, n: json.load(open(os.path.join(d, n), encoding="utf-8"))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
h16 = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
_nn = lambda v: None if v is None or (isinstance(v, float) and not math.isfinite(v)) else v
close = lambda a, b, t=1e-6: (_nn(a) is None and _nn(b) is None) or (_nn(a) is not None and _nn(b) is not None and abs(a - b) <= t * max(1.0, abs(b)))


def load_mod(name):
    m = types.ModuleType(name[:-3]); exec(compile(open(os.path.join(RUN_DIR, name), encoding="utf-8").read(), name, "exec"), m.__dict__)
    return m


env, rules, res = J(RUN_DIR, "env_a5n4.json"), J(RUN_DIR, "rules_a5n4.json"), J(RUN_DIR, "results_a5n4.json")
check(h16(rules["rules"]) == rules["hash"] == res["rules_hash"] == env["rules_hash"], "V1_rules_hash", rules["hash"])
check(h16({k: v for k, v in res.items() if k not in ("hash", "_nb_version")}) == res["hash"], "V2_results_hash", res["hash"])
man = J(RUN_DIR, "MANIFEST.json")["files"]
bad = [f for f, s in man.items() if not os.path.exists(os.path.join(RUN_DIR, f)) or sha(os.path.join(RUN_DIR, f)) != s]
check(not bad, "V3_every_file_matches_the_manifest", f"{len(man)} files" if not bad else str(bad[:3]))
check(sha(os.path.join(RUN_DIR, "ana_a5n4.py"))[:16] == env["code"]["ana_a5n4.py"] and
      sha(os.path.join(RUN_DIR, "ana_a5n3.py")) == env["inputs"]["CNS_A5_N3_QWEN/ana_a5n3.py"] and
      sha(os.path.join(RUN_DIR, "est_a5.py")) == env["inputs"]["CNS_A5_N0_BANK/est_a5.py"], "V4_the_code_is_the_code_run")
AN3, A4, EST = load_mod("ana_a5n3.py"), load_mod("ana_a5n4.py"), load_mod("est_a5.py")
Z = {}
for f in ("reads_a5n4.npz", "rcb_a5n4.npz", "caps_a5n4.npz"):
    z = np.load(os.path.join(RUN_DIR, "private", f))
    Z.update({k: z[k] for k in z.files})
M = {k.split("|", 1)[1]: v for k, v in Z.items() if k.startswith("meta|")}
Z3 = np.load(os.path.join(N3_DIR, "private", "reads_a5n3.npz"))
P, G, D = res["predictions"], res["gates"], res["descriptives"]
y = M["PL_Y"].astype(bool)
check([str(s) for s in M["PL_IDS"]] == [str(s) for s in Z3["meta|PL_IDS"]] and np.array_equal(y, Z3["meta|PL_Y"].astype(bool)),
      "V5_the_statements_are_N3_s", f"{len(y)}")
LT, CH = [int(j) for j in M["LAST_THIRD"]], [int(c) for c in M["CHAIN"]]
check(LT == [j for j, L in enumerate(CH) if L > 2 * max(CH) / 3], "V6_the_last_third_is_N3_s_chain", f"{[CH[j] for j in LT]}")


# ── written here: the simple estimands ────────────────────────────────────────────────────────────────────────
def auc(s, lab):
    s, lab = np.asarray(s, float), np.asarray(lab, bool)
    order = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    ss = s[order]; i = 0
    while i < len(ss):                                   # average ranks for ties
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    n1, n0 = lab.sum(), (~lab).sum()
    return float((r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pc3(lp):
    m = np.logaddexp(np.logaddexp(lp[:, 0], lp[:, 1]), lp[:, 2])
    return np.exp(lp[:, 2] - m)


def mass2(lp):
    return np.exp(np.logaddexp(lp[:, 0], lp[:, 1]))


mt = np.mean([mass2(Z[f"two|P-PL|{w}|{o}"]) for w in range(3) for o in (0, 1)], 0)
m_ok = lambda m, yy: bool(np.median(m[yy]) >= 0.5 and np.median(m[~yy]) >= 0.5)
check(m_ok(mt, y) == G["k13"]["P-PL|two"], "V7_K13_two_option", f"median mass {np.median(mt):.3f}")
mq = np.mean([mass2(Z[f"qdec|pos|{w}"]) for w in range(3)], 0)
check(m_ok(mq, y) == G["k13"]["P-PL|qdec_pos"], "V8_K13_Yes_No_decision", f"median mass {np.median(mq):.3f}")
s4 = np.mean([pc3(Z[f"stake|P-PL|STAKE4|{w}|{o}"]) for w in range(3) for o in (0, 1)], 0)
s2 = np.mean([pc3(Z[f"stake|P-PL|STAKE2|{w}|{o}"]) for w in range(3) for o in (0, 1)], 0)
n0 = np.mean([pc3(Z3[f"pass|P-PL|{w}|{o}"]) for w in range(3) for o in (0, 1)], 0)
p26 = P["A5-P26"]
check(close(float((s4 - n0).mean()), p26["stake4_minus_neutral"]["diff"]) and close(float((s4 - s2).mean()), p26["stake4_minus_stake2"]["diff"]),
      "V9_P26_points", f"{(s4 - n0).mean():+.5f}, {(s4 - s2).mean():+.5f}")
lo, hi = p26["stake4_minus_neutral"]["ci90"]
check(p26["reading"] == "NOT READABLE" or p26["reading"] == ("HOLDS" if lo > 0 and p26["stake4_minus_stake2"]["ci90"][0] > 0 else
                                                               "FAILS" if hi < 0.01 else "UNDECIDED"), "V10_P26_reading", p26["reading"])
x2 = np.mean([(Z[f"two|P-PL|{w}|{o}"][:, 0] - Z[f"two|P-PL|{w}|{o}"][:, 1]) * (1 if o == 0 else -1) for w in range(3) for o in (0, 1)], 0)
x3 = []
for w in range(3):
    for o in (0, 1):
        lp = Z3[f"pass|P-PL|{w}|{o}"]
        x3.append((lp[:, 0] - lp[:, 1]) * (1 if o == 0 else -1))
x3 = np.mean(x3, 0)
dA = lambda a: math.sqrt(2) * _nd_inv(a)


def _nd_inv(p):
    from statistics import NormalDist
    return NormalDist().inv_cdf(min(max(p, 1e-12), 1 - 1e-12))


d31 = dA(auc(x2, y)) - dA(auc(x3, y))
check(close(d31, P["A5-P31"]["diff"], 1e-6), "V11_P31_point", f"{d31:+.4f}")


def doubt(f, a):
    out = []
    for w in range(3):
        lpp, lpm = Z[f"rcb|{f}|{a}|plus|{w}"], Z[f"rcb|{f}|{a}|minus|{w}"]
        out.append(0.5 * ((lpp[:, 0] - lpp[:, 1]) + (lpm[:, 1] - lpm[:, 0])))   # log-odds of Yes | plus, of No | minus
    return np.mean(out, 0)


Dp, Dn = doubt("pos", "OWN"), doubt("neg", "OWN")
vp = Z["shown_yes|rcb|pos|OWN|plus|0"].astype(bool)
vn = ~Z["shown_yes|rcb|neg|OWN|plus|0"].astype(bool)
n = len(y)
V = np.concatenate([vp, vn]).astype(float); NEG = np.r_[np.zeros(n), np.ones(n)]
W = np.where(NEG == 0, V, 1 - V); R_ = (V == np.r_[y, y]).astype(float)
b, *_ = np.linalg.lstsq(np.column_stack([np.ones(2 * n), V, W, NEG, R_]), np.r_[Dp, Dn], rcond=None)
check(close(float(b[1]), P["A5-P29"]["coef"]["verdict_correct"]["b"]) and close(float(b[2]), P["A5-P29"]["coef"]["word_yes"]["b"]),
      "V12_P29_coefficients", f"verdict {b[1]:+.3f}, word {b[2]:+.3f}")
Do = doubt("pos", "OTHER")
d30 = float((Dp[vp] - Do[vp]).mean())
check(close(d30, P["A5-P30"]["by_frame"]["pos|verdict_correct"]["diff"]), "V13_P30_point_positive_frame", f"{d30:+.4f}")

# the internal score, written here: z within fold, mean over the last third
F = M["PL_FOLD"]


def zf(Pm):
    Pm = np.asarray(Pm, float).copy()
    for f in np.unique(F):
        m = F == f
        sd = Pm[m].std(0)
        Pm[m] = (Pm[m] - Pm[m].mean(0)) / np.where(sd > 0, sd, 1.0)
    return Pm


SB = zf(Z["cap|real|oof_B"])[:, LT].mean(1)
role = M["PL_ROLE"]
ok_role = all(close(auc(SB[role == ro], y[role == ro]), D["internal_auc_by_role"][ro]["S_B"]) for ro in ("known", "low", "mis"))
check(ok_role, "V14_internal_AUC_by_role", ", ".join(f"{ro} {D['internal_auc_by_role'][ro]['S_B']}" for ro in ("known", "low", "mis")))
lp3 = Z3["dec|P-PL|None|0"]; x = lp3[:, 0] - lp3[:, 1]
xk = Z["cap|real|lp"][:, 0] - Z["cap|real|lp"][:, 1]
r_k = float(np.corrcoef(x, xk)[0, 1])
check(close(r_k, G["krep"]["decision"]["r"]) and (r_k >= 0.999 or env.get("dry")), "V15_Krep_decision", f"r {r_k:.5f}")

# the CV gains and the contrasts, with the run's modules
x3p_ = AN3.quantities({k: Z3[k] for k in Z3.files if k.split("|")[0] in ("dec", "pass", "mid", "retro")}, "P-PL", True)
check(np.allclose(x3p_["x"], x), "V16_N3_s_decision_is_the_x_used")
first = {"x3p": x3p_["pass_x3"], "x3m": x3p_["mid_x3"], "x2": x2,
         "xqp": np.mean([Z[f"qdec|pos|{w}"][:, 0] - Z[f"qdec|pos|{w}"][:, 1] for w in range(3)], 0),
         "xqn": np.mean([Z[f"qdec|neg|{w}"][:, 1] - Z[f"qdec|neg|{w}"][:, 0] for w in range(3)], 0)}
side = (x > 0).astype(float)
comp = A4.composite(first, side)
g19 = A4.gain_test(AN3, EST, SB, x, y.astype(int), [], F, M["PL_IDS"], 20, 0, "v")
g23 = A4.gain_test(AN3, EST, SB, x, y.astype(int), comp, F, M["PL_IDS"], 20, 0, "v")
check(close(g19["gain"], P["A5-P19"]["gain"]) and close(g23["gain"], P["A5-P23"]["gain"]), "V17_P19_P23_points",
      f"{g19['gain']:+.5f}, {g23['gain']:+.5f}")
wrong = (x > 0) != y
E = SB * (2 * side - 1)
c24 = A4._contrast_once(AN3, E, x, comp, M["PL_MIS"].astype(bool), wrong, M["PL_BANK"].astype(float))
check(close(c24[0], P["A5-P24"]["contrast"]), "V18_P24_point", f"{c24[0]:+.4f}")
for k in ("A5-P19", "A5-P23", "A5-P24", "A5-P25", "A5-P28"):
    v = P[k]
    pt, (l_, h_) = v.get("gain", v.get("contrast")), v["ci90"]
    check(pt is None or not (np.isfinite(l_) and np.isfinite(h_)) or l_ - 1e-9 <= pt <= h_ + 1e-9 or v["reading"] == "NOT READABLE",
          f"V19_{k}_interval_holds_its_point", f"{pt} in [{l_}, {h_}]" if pt is not None else "")
ps = {k: v for k, v in res["holm"].items()}
check(set(ps) == set(rules["rules"]["holm"]["N4"]), "V20_Holm_family_is_the_registered_one", str(sorted(ps)))
n4b = res["n4b"]
check(n4b["gate"] == ("OPEN" if (n4b["a"] and n4b["b"] and n4b["c"]) else "CLOSED") and
      n4b["b"] == (P["A5-P23"]["reading"] == "HOLDS"), "V21_N4b_gate_follows_its_rule", n4b["gate"])
cos = Z["cap|real|cos_B"]
check(n4b["c"] == bool(sum(cos[j] > 0.5 for j in LT) > len(LT) / 2), "V22_split_half_stability", ", ".join("%.2f" % cos[j] for j in LT))
n_pass = sum(c for c, _ in CHECKS)
print(f"verify_a5n4: {n_pass}/{len(CHECKS)} checks pass" + ("" if n_pass == len(CHECKS) else f"; FAILED: {[l for c, l in CHECKS if not c]}"))
sys.exit(0 if n_pass == len(CHECKS) else 1)
