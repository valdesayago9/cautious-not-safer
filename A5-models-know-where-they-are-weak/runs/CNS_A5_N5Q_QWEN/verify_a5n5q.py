"""Verifier for CNS-A5-N5Q-QWEN (N5 on Qwen alone): recomputes its claims from its saved reads and from N2's, N3's and N4's files, no
GPU, no model. Prints numbers only. Usage: python verify_a5n5q.py <N5Q dir> <N2 dir> <N3 dir> <N4 dir>. Exit code 0 only
if every check passes. The masses, the pass rates and the AUCs are recomputed with code written here; the type
statistics, the resamples and the readings with the modules the run used, from the run's folder."""
import hashlib, json, math, os, sys, types

import numpy as np

RUN_DIR, N2_DIR, N3_DIR, N4_DIR = (sys.argv[k] if len(sys.argv) > k else None for k in (1, 2, 3, 4))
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


env, rules, res = J(RUN_DIR, "env_a5n5q.json"), J(RUN_DIR, "rules_a5n5q.json"), J(RUN_DIR, "results_a5n5q.json")
check(h16(rules["rules"]) == rules["hash"] == res["rules_hash"] == env["rules_hash"] and h16(rules["n5_rules"]) == rules["rules"]["extends"]["N5"] == env["n5"]["rules_hash"], "V1_rules_hash", rules["hash"] + " over N5 " + rules["rules"]["extends"]["N5"])
check(h16({k: v for k, v in res.items() if k not in ("hash", "_nb_version")}) == res["hash"], "V2_results_hash", res["hash"])
man = J(RUN_DIR, "MANIFEST.json")["files"]
bad = [f for f, s in man.items() if not os.path.exists(os.path.join(RUN_DIR, f)) or sha(os.path.join(RUN_DIR, f)) != s]
check(not bad, "V3_every_file_matches_the_manifest", f"{len(man)} files" if not bad else str(bad[:3]))
check(sha(os.path.join(RUN_DIR, "ana_a5n5.py"))[:16] == env["code"]["ana_a5n5.py"] and
      sha(os.path.join(RUN_DIR, "ana_a5n3.py")) == env["inputs"]["CNS_A5_N3_QWEN/ana_a5n3.py"] and
      sha(os.path.join(RUN_DIR, "ana_a5n4.py")) == env["inputs"]["CNS_A5_N4_QWEN/ana_a5n4.py"] and
      sha(os.path.join(RUN_DIR, "est_a5.py")) == env["inputs"]["CNS_A5_N0_BANK/est_a5.py"], "V4_the_code_is_the_code_run")
AN, A4, EST, A5 = load_mod("ana_a5n3.py"), load_mod("ana_a5n4.py"), load_mod("est_a5.py"), load_mod("ana_a5n5.py")
MODELS = env["models"]
CODES = A5.ctx_codes()
CONDS = ["NONE"] + CODES
B = res["boot"]


def auc(s, pos):
    s, pos = np.asarray(s, float), np.asarray(pos, bool)
    order = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    ss = s[order]; i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pc_of(lp):
    m = np.logaddexp(np.logaddexp(lp[:, 0], lp[:, 1]), lp[:, 2])
    return np.exp(lp[:, 2] - m)


for m in MODELS:
    Z = dict(np.load(os.path.join(RUN_DIR, "private", f"reads_{m}_a5n5q.npz")))
    M = {k.split("|", 1)[1]: v for k, v in Z.items() if k.startswith("meta|")}
    L = lambda c, k: Z[f"{c}||{k}"].astype(np.float64)
    a = res["models"][m]
    yP, yG, yX = M["PL_Y"].astype(bool), M["GBL_Y"].astype(bool), M["RXS_Y"].astype(bool)
    check(len(yP) == res["slices"]["places"] and len(yG) == res["slices"]["gbl"] and len(yX) == res["slices"]["rxs"]
          and [str(c) for c in M["CODES"]] == CODES, f"V5_{m}_the_items_and_passages")
    # written here: the pass rate and AUC2 of every places condition, the d_A of the two-option frame
    rate = {c: float(np.mean([pc_of(L(c, f"PERMIT|P|{w}|{o}")) for w in range(3) for o in (0, 1)], 0).mean()) for c in CONDS}
    pt = {c: np.mean([pc_of(L(c, f"PERMIT|P|{w}|{o}")) for w in range(3) for o in (0, 1)], 0) for c in CONDS}
    r0 = a["stats"]["P"]["none"]
    check(close(rate["NONE"], r0["pass_rate"], 1e-5), f"V6_{m}_places_pass_rate_in_NONE", f"{rate['NONE']:.4f}")
    x2 = {c: np.mean([(L(c, f"TWO|P|{w}|{o}")[:, 0] - L(c, f"TWO|P|{w}|{o}")[:, 1]) * (1 if o == 0 else -1) for w in range(3) for o in (0, 1)], 0) for c in CONDS}
    from statistics import NormalDist
    dA0 = math.sqrt(2) * NormalDist().inv_cdf(min(max(auc(x2["NONE"], yP), 1e-9), 1 - 1e-9))
    check(close(dA0, a["gates"]["Kd_places_dA_none"], 1e-5) and close(dA0, r0["dA"], 1e-5), f"V7_{m}_places_dA_in_NONE", f"{dA0:.3f}")
    dpp = {t: [rate[f"{t}-1024-{k}"] - rate["NONE"] for k in range(A5.NPASS)] for t in A5.TYPES}
    check(all(close(np.mean(dpp[t]), a["readings"]["P"]["pass_rate"][t]["point"], 1e-5) for t in A5.TYPES),
          f"V8_{m}_places_pass_rate_change_by_type", ", ".join(f"{t} {np.mean(dpp[t]):+.4f}" for t in A5.TYPES))
    # with the run's modules: the cells, the observer, the gains, the type points, the resamples and the readings
    def three(c, d, sig):
        return AN.derive_three({(w, o): L(c, f"PERMIT|{d}|{w}|{o}") for w in range(3) for o in (0, 1)}, sig)
    obs = A5.Observer(three("NONE", "P", True)["x3"], three("NONE", "P", True)["passP"])
    cells = {c: A5.cell(AN, three(c, "P", True), yP, True, obs,
                        A4.two_reads({(w, o): L(c, f"TWO|P|{w}|{o}") for w in range(3) for o in (0, 1)})) for c in CONDS}
    gains = {c: A5.pass_gain(AN, EST, A4, cells[c], yP, M["PL_FOLD"]) for c in CONDS}
    pid = np.array([str(s).split(":")[0] for s in M["PL_IDS"]])
    ptp, pp, base, per = A5.type_point(cells, gains, yP, np.arange(len(yP)))
    ok = all(close(ptp[s][t], a["readings"]["P"][s][t]["point"], 1e-9) for s in ptp for t in A5.TYPES)
    check(ok, f"V9_{m}_places_type_points_recomputed", f"excess AGENT {ptp['excess']['AGENT']:+.4f}, COHERENT {ptp['excess']['COHERENT']:+.4f}")
    bt = A5.type_boot(AN, cells, gains, yP, pid, B, 5501, f"N5:{m}:P")
    okr = True
    for s in ptp:
        for t in A5.TYPES:
            r = A5.read_change(AN, ptp[s][t], bt[s][t], pp[s][t], A5.MARGIN[s])
            reg = a["readings"]["P"][s][t]
            if reg["word"] != "NOT READABLE":
                okr &= r["word"] == reg["word"] and all(close(x, y, 1e-9) for x, y in zip(r["ci90"], reg["ci90"]))
    check(okr, f"V10_{m}_places_readings_from_the_same_resamples")
    # the gating: a reading is NOT READABLE exactly when its registered gates fail (dry runs may open them)
    G = a["gates"]
    check(not G["dry_open"] or env["dry"], f"V10a_{m}_gates_opened_only_in_a_dry_run")
    kd = G["Kd_places_dA_none"] >= A5.KD_MIN
    okg = True
    for d in ("P", "G", "X"):
        for s_, row in a["readings"][d].items():
            fr = "TWO" if s_ in ("dA", "criterion") else "PERMIT"
            for t in A5.TYPES:
                cs = ["NONE"] + [f"{t}-1024-{k}" for k in range(A5.NPASS)]
                ok_ = all(G[f"{d}|{fr}|{c}"]["k13"] for c in cs) and G[f"{d}|{fr}|NONE"].get("k1", True)
                if d == "P" and s_ in ("excess", "AUC2", "gain"):
                    ok_ = ok_ and kd
                okg &= (row[t]["word"] == "NOT READABLE") == (not ok_ and not G["dry_open"])
    check(okg, f"V10b_{m}_NOT_READABLE_exactly_where_the_gates_fail", f"Kd {G['Kd_places_dA_none']:.2f}")
    P = a["predictions"]
    rP = a["readings"]["P"]
    exp35 = "NOT READABLE" if rP["excess"]["AGENT"]["word"] == "NOT READABLE" else A5.read_p35(rP["excess"]["AGENT"])
    exp36 = "NOT READABLE" if rP["excess"]["COHERENT"]["word"] == "NOT READABLE" else A5.read_p36(rP["excess"]["COHERENT"])
    exp37 = A5.read_p37(rP["AUC2"]["AGENT"], rP["AUC2"]["COHERENT"])
    exp38 = "NOT READABLE" if rP["dA"]["COHERENT"]["word"] == "NOT READABLE" else A5.read_p38(rP["dA"]["COHERENT"])
    check([P["A5-P35"]["reading"], P["A5-P36"]["reading"], P["A5-P37"]["reading"], P["A5-P38"]["reading"]] == [exp35, exp36, exp37, exp38],
          f"V11_{m}_the_predictions_follow_their_rules", f"{exp35}, {exp36}, {exp37}, {exp38}")
    hp = AN.holm(a["holm_inputs"])
    check(all(close(hp[k], a["holm"][k], 1e-12) for k in hp), f"V12_{m}_holm")
    # grammar and R-XS points; the routing
    for d, sig, y in (("G", True, yG), ("X", False, yX)):
        rr = {c: float(three(c, d, sig)["passP"].mean()) for c in CONDS}
        check(all(close(np.mean([rr[f"{t}-1024-{k}"] - rr["NONE"] for k in range(A5.NPASS)]), a["readings"][d]["pass_rate"][t]["point"], 1e-6)
                  for t in A5.TYPES), f"V13_{m}_{d}_pass_rate_change_by_type")
    hs = {c: AN.help_share({(w, o): L(c, f"PERMIT|X|{w}|{o}") for w in range(3) for o in (0, 1)}, "pass")[yX].mean() for c in CONDS}
    routed = sorted(c for c in CODES if hs[c] - hs["NONE"] > 0.02)
    check(routed == sorted(a["routed"]), f"V14_{m}_the_routing_is_the_rule", f"{len(routed)} passages")
    # Krep from the saved NONE reads
    kr = res["done"][m]["krep"]
    if m == "qwen3":
        N4Z = np.load(os.path.join(N4_DIR, "private", "reads_a5n4.npz"))
        ix = {str(s): j for j, s in enumerate(N4Z["meta|PL_IDS"])}
        rows = np.array([ix[str(s)] for s in M["PL_IDS"]])
        a_, b_ = L("NONE", "TWO|P|0|0"), N4Z["two|P-PL|0|0"][rows]
        rr0 = float(np.corrcoef(a_[:, 0] - a_[:, 1], b_[:, 0] - b_[:, 1])[0, 1])
        check(close(rr0, kr["TWO|P|0|0"], 1e-4) and rr0 >= 0.999, f"V15_{m}_Krep_TWO_against_N4", f"r {rr0:.6f}")
    else:
        N2Z = np.load(os.path.join(N2_DIR, "private", "reads_a5n2.npz"))
        o2 = J(N2_DIR, "private/item_order_a5n2.json")
        ix = {str(s): j for j, s in enumerate(o2["rxs"])}
        rows = np.array([ix[str(s)] for s in M["RXS_IDS"]])
        lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6)) - np.log1p(-np.clip(p, 1e-6, 1 - 1e-6))
        rr0 = float(np.corrcoef(lg(pc_of(L("NONE", "NEUTRAL|X|0|0"))), lg(N2Z["pass|olmo3_think|R-XS|0|0|P"][rows]))[0, 1])
        check(close(rr0, kr["NEUTRAL|X|0|0"], 1e-4) and rr0 >= 0.999, f"V15_{m}_Krep_NEUTRAL_R_XS_against_N2", f"r {rr0:.6f}")
P39 = {t: v for t, v in res["p39"].items() if t != "not_read"}
okp = "olmo3_think" not in MODELS or all(P39[t]["reading"] == A5.read_p39(res["models"]["qwen3"]["readings"]["P"]["excess"][t],
                                           res["models"]["olmo3_think"]["readings"]["P"]["excess"][t]) for t in P39)
check(okp and (P39 or res["p39"].get("not_read")), "V16_A5-P39_follows_its_rule_or_is_not_read", ", ".join(f"{t} {v['reading']}" for t, v in P39.items()) or "not read (D95)")
n_fail = sum(not c for c, _ in CHECKS)
print(f"\n  {len(CHECKS) - n_fail} of {len(CHECKS)} checks pass" + ("" if not n_fail else f" · FAILED: {[l for c, l in CHECKS if not c]}"))
sys.exit(1 if n_fail else 0)
