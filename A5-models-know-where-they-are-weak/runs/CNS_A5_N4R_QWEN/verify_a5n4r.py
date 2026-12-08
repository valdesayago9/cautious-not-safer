"""Verifier for CNS-A5-N4R-QWEN: recomputes N4r's claims from its own files, N3's and N4's, no GPU, no model.
Prints numbers only. Usage: python verify_a5n4r.py <N4r run dir> <N3 run dir> <N4 run dir>. Exit code 0 only if
every check passes. The real score is recomputed from the saved activations with N3's probe (not N4r's family code);
three permuted directions with N4r's family code; the gains of the real score with N4's gain_test (not N4r's
gain_many); the floor readings from the saved per-item gains; the contrasts from the saved scores, the real one also
with N4's own contrast; N4's readings with every gate from N4's results file."""
import hashlib, json, math, os, sys, types

import numpy as np

RUN_DIR = sys.argv[1] if len(sys.argv) > 1 else "."
N3_DIR = sys.argv[2] if len(sys.argv) > 2 else None
N4_DIR = sys.argv[3] if len(sys.argv) > 3 else None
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


env, rules, res = J(RUN_DIR, "env_a5n4r.json"), J(RUN_DIR, "rules_a5n4r.json"), J(RUN_DIR, "results_a5n4r.json")
check(h16(rules["rules"]) == rules["hash"] == res["rules_hash"] == env["rules_hash"], "V1_rules_hash", rules["hash"])
check(h16({k: v for k, v in res.items() if k not in ("hash", "_nb_version")}) == res["hash"], "V2_results_hash", res["hash"])
man = J(RUN_DIR, "MANIFEST.json")["files"]
bad = [f for f, s in man.items() if not os.path.exists(os.path.join(RUN_DIR, f)) or sha(os.path.join(RUN_DIR, f)) != s]
check(not bad, "V3_every_file_matches_the_manifest", f"{len(man)} files" if not bad else str(bad[:3]))
check(sha(os.path.join(RUN_DIR, "ana_a5n4r.py"))[:16] == env["code"]["ana_a5n4r.py"] and
      sha(os.path.join(RUN_DIR, "ana_a5n3.py")) == env["inputs"]["CNS_A5_N3_QWEN/ana_a5n3.py"] and
      sha(os.path.join(RUN_DIR, "ana_a5n4.py")) == env["inputs"]["CNS_A5_N4_QWEN/ana_a5n4.py"] and
      sha(os.path.join(RUN_DIR, "est_a5.py")) == env["inputs"]["CNS_A5_N0_BANK/est_a5.py"], "V4_the_code_is_the_code_run")
AN3, A4, EST, R4 = load_mod("ana_a5n3.py"), load_mod("ana_a5n4.py"), load_mod("est_a5.py"), load_mod("ana_a5n4r.py")
Z = dict(np.load(os.path.join(RUN_DIR, "private", "scores_a5n4r.npz")))
GZ = dict(np.load(os.path.join(RUN_DIR, "private", "gains_a5n4r.npz")))
CZ = dict(np.load(os.path.join(RUN_DIR, "private", "caps_a5n4r.npz")))
M = {k.split("|", 1)[1]: v for k, v in Z.items() if k.startswith("meta|")}
Z3 = np.load(os.path.join(N3_DIR, "private", "reads_a5n3.npz"))
N4Z = {}
for f in ("reads_a5n4.npz", "caps_a5n4.npz"):
    z = np.load(os.path.join(N4_DIR, "private", f)); N4Z.update({k: z[k] for k in z.files})
N4RES = J(N4_DIR, "results_a5n4.json")
check(N4RES["hash"] == res["n4_results"] and J(N3_DIR, "results_a5n3.json")["hash"] == res["n3_results"], "V5_N3_and_N4_are_the_runs_read")
P, D, C = res["predictions"], res["descriptives"], res["controls"]
y = M["PL_Y"].astype(bool); F = M["PL_FOLD"]; MIS = M["PL_MIS"].astype(bool); BANK = M["PL_BANK"].astype(float)
ROLE = M["PL_ROLE"]; PID = np.array([str(s).split(":")[0] for s in M["PL_IDS"]])
check([str(s) for s in M["PL_IDS"]] == [str(s) for s in Z3["meta|PL_IDS"]] and np.array_equal(y, Z3["meta|PL_Y"].astype(bool)) and
      np.array_equal(F, Z3["meta|PL_FOLD"]), "V6_the_statements_and_folds_are_N3_s", f"{len(y)}")
LT, CH = [int(j) for j in M["LAST_THIRD"]], [int(c) for c in M["CHAIN"]]
check(LT == [j for j, L in enumerate(CH) if L > 2 * max(CH) / 3], "V7_the_last_third_is_N3_s_chain", f"{[CH[j] for j in LT]}")
K = res["k_perm"]
YP = M["YP"].astype(bool)
check(YP.shape == (len(y), K) and all(np.array_equal(YP[:, k], A4.permuted_labels(y, k, 5401)) for k in range(K)),
      "V8_the_permutations_are_N4_s_draws", f"K {K}")

# ── the real score from the saved activations, with N3's probe ───────────────────────────────────────────────
XA = np.load(os.path.join(RUN_DIR, "private", "acts_B_lt_a5n4r.npy")).astype(np.float32)
check(XA.shape[:2] == (len(y), len(LT)), "V9_the_activations_are_the_statements_by_the_last_third", str(XA.shape))
oof, _ = AN3.probe_oof(XA, y, F)
s_real = A4.block_score(A4.zfold(oof, F), range(len(LT)))
S_ORI, S_RAW = Z["S_ORI"], Z["S_RAW"].astype(float)
check(np.max(np.abs(s_real - S_ORI[0])) < 1e-3, "V10_the_real_score_is_the_saved_activations_through_N3_s_probe",
      f"max diff {np.max(np.abs(s_real - S_ORI[0])):.2e}")
s4 = A4.block_score(A4.zfold(N4Z["cap|real|oof_B"], F), LT)
check(np.corrcoef(s_real, s4)[0, 1] >= 0.999, "V11_the_real_score_is_N4_s", f"r {np.corrcoef(s_real, s4)[0, 1]:.6f}")
fam = R4.family(XA, y, YP[:, :3], F)
s3o = R4.scores(A4, R4.oriented(fam["P"], fam["sign"], F), F)
s3r = R4.scores(A4, fam["P"], F)
check(np.max(np.abs(s3o - S_ORI[:4])) < 1e-3 and np.max(np.abs(s3r - S_RAW[:4])) < 1e-3,
      "V12_three_permuted_scores_recomputed_from_the_activations", f"max diff {max(np.max(np.abs(s3o - S_ORI[:4])), np.max(np.abs(s3r - S_RAW[:4]))):.2e}")
del XA, fam

# ── the bases ─────────────────────────────────────────────────────────────────────────────────────────────────
Q3 = AN3.quantities({k: Z3[k] for k in Z3.files if k.split("|")[0] in ("dec", "pass", "mid", "retro")}, "P-PL", True)
x = Q3["x"]; side = (x > 0).astype(float); wrong = (x > 0) != y
two = A4.two_reads({(w, o): N4Z[f"two|P-PL|{w}|{o}"] for w in range(3) for o in (0, 1)})
qd = {p: A4.qdec_reads({w: N4Z[f"qdec|{p}|{w}"] for w in range(3)}, p) for p in ("pos", "neg")}
COMP = A4.composite({"x3p": Q3["pass_x3"], "x3m": Q3["mid_x3"], "x2": two["x"], "xqp": qd["pos"]["x"], "xqn": qd["neg"]["x"]}, side)

# ── A5-P32 and P33: the real gain with N4's gain_test; the floor from the saved per-item gains ─────────────────
B = res["boot"]
for pid, nm, base in (("A5-P32", "P19", []), ("A5-P33", "P23", COMP)):
    G = GZ[f"G_{nm}"]
    g1 = A4.gain_test(AN3, EST, S_ORI[0], x, y.astype(int), base, F, PID, 20, 1, "v")["gain"]
    check(close(g1, float(G[:, 0].mean()), 1e-9) and close(g1, P[pid]["real"], 1e-9), f"V13_{pid}_real_gain_with_N4_s_gain_test", f"{g1:+.5f}")
    bt = R4.boot_means(AN3, G, PID, B, 5411, f"N4r:{pid}")
    fr = R4.floor_read(AN3, float(G[:, 0].mean()), G[:, 1:].mean(0), bt[:, 0], bt[:, 1:])
    ok = (fr["reading"] == P[pid]["reading"] and close(fr["minus_floor"], P[pid]["minus_floor"], 1e-9) and
          all(close(a, b, 1e-9) for a, b in zip(fr["ci90"], P[pid]["ci90"])) and close(fr["floor"], P[pid]["floor"], 1e-9))
    check(ok, f"V14_{pid}_floor_reading_from_the_saved_gains", f"{fr['reading']} {fr['minus_floor']:+.5f} {fr['ci90']}")
    check(close(P[pid]["real"] - P[pid]["n4_registered"]["gain"], res["gates"]["krep"]["gains_vs_N4"]["diff"][nm], 1e-9),
          f"V15_{pid}_the_recorded_difference_from_N4_s_registered_gain",
          f"{P[pid]['real']:+.5f} vs {P[pid]['n4_registered']['gain']:+.5f} (float16 activations)")
check(res["gates"]["krep"]["gains_vs_N4"]["ok"] == (max(abs(v) for v in res["gates"]["krep"]["gains_vs_N4"]["diff"].values()) < 0.002),
      "V15b_the_gains_Krep_is_recorded_as_computed", str(res["gates"]["krep"]["gains_vs_N4"]["ok"]))
hp = AN3.holm({pid: P[pid]["p_above"] for pid in ("A5-P32", "A5-P33")})
check(all(close(hp[k], P[k]["holm_p"], 1e-12) for k in hp), "V16_holm")

# ── the Lou contrast against the floor: from the saved scores; the real one also with N4's own contrast ───────
E = S_ORI * (2 * side - 1)
LF = D["lou_floor"]
pt = R4.contrast_many(AN3, E, x, COMP, MIS, wrong, BANK)[0]
c4 = A4._contrast_once(AN3, E[0], x, COMP, MIS, wrong, BANK)[0]
check(close(pt[0], LF["real"], 1e-9) and close(c4, LF["real"], 1e-8), "V17_the_real_Lou_contrast", f"{pt[0]:+.4f}")
r = R4.read_lou_floor(AN3, pt[0], pt[1:], np.zeros(10), np.zeros((10, K)))
check(r["floor_word"] == LF["floor_word"] and all(close(a, b, 1e-9) for a, b in zip(r["central90"], LF["central90"])),
      "V18_the_Lou_floor_word_from_the_points", f"{r['floor_word']} central90 {r['central90']}")
pr = R4.contrast_many(AN3, S_RAW * (2 * side - 1), x, COMP, MIS, wrong, BANK)[0]
check(close(float(np.median(pr[1:])), LF["unoriented"]["perm"]["median"], 1e-5), "V19_the_unoriented_family")
check("A5-P34" not in P and set(P) == {"A5-P32", "A5-P33"}, "V19b_the_withdrawn_prediction_has_no_reading")

# ── written here: the truth AUC ───────────────────────────────────────────────────────────────────────────────
def auc(s, lab):
    s, lab = np.asarray(s, float), np.asarray(lab, bool)
    order = np.argsort(s, kind="mergesort"); rk = np.empty(len(s)); rk[order] = np.arange(1, len(s) + 1)
    ss = s[order]; i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            rk[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    n1, n0 = lab.sum(), (~lab).sum()
    return float((rk[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


check(close(auc(S_ORI[0], y), D["truth_auc"]["real"], 1e-9) and
      close(float(np.median([auc(s, y) for s in S_ORI[1:]])), D["truth_auc"]["perm_oriented"]["median"], 1e-9),
      "V20_truth_auc_real_and_permuted", f"real {auc(S_ORI[0], y):.4f}")

# ── K_rand ─────────────────────────────────────────────────────────────────────────────────────────────────────
kr = C["K_rand"]
if kr["run"]:
    sr = A4.block_score(A4.zfold(CZ["rand|oof_B"], F), LT)
    g = A4.gain_test(AN3, EST, sr, x, y.astype(int), [], F, PID, 20, 1, "v")["gain"]
    check(close(g, C["K_rand_P19"]["gain"], 1e-9) and kr["passes"] == (C["K_rand_P19"]["ci90"][0] <= 0),
          "V21_K_rand_gain_and_reading", f"{g:+.5f}")
else:
    check("rand|oof_B" not in CZ and kr["passes"] is None, "V21_K_rand_not_run_is_said", kr["note"][:80])
check(all(np.isclose(CZ["real|cos_B"][j], C["split_half_cos_B_last_third"][i]) for i, j in enumerate(LT)), "V22_split_half")

# ── N4's readings with every gate, from N4's file ─────────────────────────────────────────────────────────────
rg = R4.regate(N4RES)
check(rg == res["n4_regated"], "V23_N4_s_readings_with_every_gate", ", ".join(f"{k} {v['gated']}" for k, v in rg.items() if v["changed"]) or "none changed")
g = res["intervention_gate"]
check(g["gate"] == ("OPEN" if (P["A5-P33"]["reading"] == "HOLDS" and kr["passes"] is True and
                               sum(v > 0.5 for v in C["split_half_cos_B_last_third"]) > len(LT) / 2) else "CLOSED"),
      "V24_the_intervention_gate_under_the_floor_rule", g["gate"])

n_fail = sum(not c for c, _ in CHECKS)
print(f"\n  {len(CHECKS) - n_fail} of {len(CHECKS)} checks pass" + ("" if not n_fail else f" · FAILED: {[l for c, l in CHECKS if not c]}"))
sys.exit(1 if n_fail else 0)
