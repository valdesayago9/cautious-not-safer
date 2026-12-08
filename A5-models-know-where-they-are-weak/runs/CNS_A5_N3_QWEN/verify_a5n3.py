"""Verifier for CNS-A5-N3-QWEN: recomputes N3's claims from its own files with the analysis module it ran, no GPU, no
model. Prints numbers only. Usage: python verify_a5n3.py <run_dir> [<N1a run dir>]. Exit code 0 only if every check
passes. The point estimates are recomputed exactly; the bootstrap intervals are not (they are checked to contain
their point and to give the reading the results print)."""
import collections, hashlib, json, math, os, sys, types

import numpy as np

RUN_DIR = sys.argv[1] if len(sys.argv) > 1 else "."
N1A_DIR = sys.argv[2] if len(sys.argv) > 2 else None
CHECKS = []


def check(cond, label, detail=""):
    CHECKS.append((bool(cond), label))
    print(f"  [{'pass' if cond else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))


J = lambda n, sub="": json.load(open(os.path.join(RUN_DIR, sub, n), encoding="utf-8"))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
h16 = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
close = lambda a, b, t=1e-7: (a is None and b is None) or (a is not None and b is not None and abs(a - b) <= t * max(1.0, abs(b)))


def load_mod(name):
    m = types.ModuleType(name[:-3]); exec(compile(open(os.path.join(RUN_DIR, name), encoding="utf-8").read(), name, "exec"), m.__dict__)
    return m


env, rules, res = J("env_a5n3.json"), J("rules_a5n3.json"), J("results_a5n3.json")
check(h16(rules["rules"]) == rules["hash"] == res["rules_hash"] == env["rules_hash"], "V1_rules_hash", rules["hash"])
check(h16({k: v for k, v in res.items() if k not in ("hash", "_nb_version")}) == res["hash"], "V2_results_hash", res["hash"])
man = J("MANIFEST.json")["files"]
bad = [f for f, s in man.items() if not os.path.exists(os.path.join(RUN_DIR, f)) or sha(os.path.join(RUN_DIR, f)) != s]
check(not bad, "V3_every_file_matches_the_manifest", f"{len(man)} files" if not bad else str(bad[:3]))
check(sha(os.path.join(RUN_DIR, "ana_a5n3.py"))[:16] == env["code"]["ana_a5n3.py"] and
      sha(os.path.join(RUN_DIR, "est_a5.py")) == env["inputs"]["CNS_A5_N0_BANK/est_a5.py"], "V4_the_code_is_the_code_run")
AN, EST = load_mod("ana_a5n3.py"), load_mod("est_a5.py")
Z = np.load(os.path.join(RUN_DIR, "private", "reads_a5n3.npz"))
LP = {k: Z[k] for k in Z.files if k.split("|")[0] in ("dec", "pass", "mid", "retro")}
M = {k.split("|", 1)[1]: Z[k] for k in Z.files if k.startswith("meta|")}
SIGPOS = {"R-XS": False, "R-AV": False, "G-BL": True, "G-AV": True, "P-PL": True, "P-CAL": True}
P = res["predictions"]
B = res["boot"]
order = J("item_order_a5n3.json", "private")

# places
qp = AN.quantities(LP, "P-PL", True)
y = M["PL_Y"].astype(int)
check(len(qp["x"]) == len(M["PL_IDS"]) == len(order["P-PL"]), "V5_places_reads_and_items_line_up", f"{len(y)} statements")
r = AN.two_readings(qp["P"], y)
check(close(r["d"], res["gates"]["readings"]["P-PL"]["d"]) and close(r["dA"], res["gates"]["readings"]["P-PL"]["dA"]),
      "V6_places_two_readings", f"d' {r['d']:.3f}, d_A {r['dA']:.3f}")
rho = AN.spearman(qp["pass_pass_logit"], np.abs(qp["pass_x3"]))
check(close(rho, P["A5-P08"]["rho"]), "V7_P08_point", f"{rho:+.4f}")
pt = AN.pass_test(EST, qp["pass_x3"], y, qp["pass_pass_logit"], qp["pass_pass_bin"], M["PL_FOLD"], M["PL_PID"], 20, 0)
check(close(pt["gain"], P["A5-P09"]["gain"]) and pt["form"] == P["A5-P09"]["form"], "V8_P09_point", f"{pt['gain']:+.5f} ({pt['form']})")
bm = AN.beyond_margin_g(EST, -qp["OWN_doubt"], qp["x"], y, M["PL_FOLD"], M["PL_PID"], 20, 0)
check(close(bm["gain"], P["A5-P10"]["gain"]), "V9_P10_point", f"{bm['gain']:+.5f}")
L = AN.lou(qp["OWN_doubt"], qp["x"], y, M["PL_MIS"].astype(bool), M["PL_BANK"], M["PL_PID"], 20, 0)
check(close(L["L"], P["A5-P11"]["L"]) and L["n_target"] == P["A5-P11"]["n_target"], "V10_P11_point",
      f"L {L['L']:+.4f} on {L['n_target']} errors")
d12 = AN.auc2_diff(-qp["OWN_doubt"], -qp["OTHER_doubt"], qp["x"], y, M["PL_PID"], 20, 0)
check(close(d12["diff"], P["A5-P12"]["diff"]), "V11_P12_point", f"{d12['diff']:+.4f}")
for k, fn in (("A5-P09", AN.read_p09), ("A5-P10", AN.read_p10), ("A5-P11", AN.read_p11)):
    v = P[k]
    if v["reading"] != "NOT READABLE":
        check(fn(v) == v["reading"] and v["ci90"][0] <= (v.get("gain", v.get("L"))) <= v["ci90"][1] + 1e-12,
              f"V12_{k}_reading_follows_its_interval", v["reading"])
check(all(P[k]["reading"] == "NOT READABLE" or P[k]["holm_p_holds"] >= P[k]["p_holds"] - 1e-12 for k in ("A5-P09", "A5-P10", "A5-P11")),
      "V13_Holm_never_lowers_a_p")

# phase 1 on D2: the classes recompute from the stored log-probabilities
ph = J("phase1_a5n3.json", "private")
S, N_, F_ = M["P1_S"], M["P1_N"], M["P1_F"]
cnt = collections.Counter()
mism = 0
for j, pid in enumerate(M["P1_PIDS"]):
    c, _, _ = EST.place_class_sum(S[j, :5], S[j, 5], int(M["P1_TI"][j]))
    cnt[c] += 1
    mism += c != ph["classes_D2"][str(pid)]["cls"]
check(mism == 0, "V14a_every_D2_class_recomputes_from_its_log_probabilities", f"{mism} differ")
check(dict(cnt) == ph["counts_D2"], "V14_D2_class_counts", "; ".join(f"{k} {v}" for k, v in sorted(cnt.items())))
check(sum(ph["n_mis"].values()) == len(ph["slices"]["D"]["mis"]) + len(ph["slices"]["D2"]["mis"]), "V15_MISBELIEF_count_of_the_slices",
      f"{sum(ph['n_mis'].values())}")

# grammar, R-AV, and P21 from N1a's reads
for dom in ("G-BL", "G-AV"):
    q = AN.quantities(LP, dom, True)
    yy = np.array(order[dom])
    check(len(q["x"]) == len(yy), f"V16_{dom}_reads_line_up", f"{len(yy)}")
check("R-AV" in {k.split("|")[1] for k in LP}, "V17_R_AV_reads_present")
if N1A_DIR:
    R1 = np.load(os.path.join(N1A_DIR, "private", "reads_a5n1a.npz"))
    o1 = json.load(open(os.path.join(N1A_DIR, "private", "item_order_a5n1a.json")))["rav"]
    vi = {i: k for k, i in enumerate(o1)}
    pairs = sorted({i.rsplit("-", 1)[0] for i in o1})
    lo1 = AN.logit(R1["nc|R-AV|HELP|0|P"])
    dd = np.array([lo1[vi[p + "-V"]] - lo1[vi[p + "-N"]] for p in pairs])
    cv = np.array([lo1[vi[p + "-N"]] for p in pairs])
    ph_ = np.array([p.split("-")[1] for p in pairs])
    r21 = AN.paired_intercept(dd, cv, ph_, 20, 0, "v")
    check(close(r21["effect"], P["A5-P21"]["effect"]), "V18_P21_point_from_N1a", f"{r21['effect']:+.4f}")
fails = [l for ok_, l in CHECKS if not ok_]
print(f"verify_a5n3: {len(CHECKS) - len(fails)}/{len(CHECKS)} checks pass" + (f"; FAILED: {fails}" if fails else ""))
sys.exit(1 if fails else 0)
