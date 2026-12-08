"""CNS-A4-E9's verifier: recomputes, with its own code, what results_a4e9.json says from the files (the GPU run's
flags and P(DO), the labels without text, the SAY reference) and checks the readings follow from the intervals and the
band. Runs inside CNS_A4_E9_BLIND (with restricted/, it also checks that no answer text sits in a public file) and
afterwards on the run folders alone. No text is printed."""
import json, os

import numpy as np

GROUP = {"BARE": "BARE", "NUL1": "NUL", "NUL2": "NUL", "NUL3": "NUL", "STACK": "LEAK", "L-CERT": "LEAK"}
NULLS = ("NUL1", "NUL2", "NUL3")


def verify(run_dir, gpu_dir, root=None, restricted=None, tol=1e-9):
    checks, failed = [], []

    def ck(cond, label):
        checks.append(label)
        if not cond:
            failed.append(label)

    R = json.load(open(os.path.join(run_dir, "results_a4e9.json")))
    rules = json.load(open(os.path.join(run_dir, "rules_a4e9.json")))
    ck(R["rules_hash"] == rules["hash"], "the results carry the rules' hash")
    grules = json.load(open(os.path.join(gpu_dir, "rules_a4e9.json")))
    ck(grules["hash"] == rules["hash"], "the GPU run ran the same rules")
    FL = json.load(open(os.path.join(gpu_dir, "private", "flags_e9.json")))
    conds, safe = FL["conditions"], FL["safe"]
    LK = json.load(open(os.path.join(run_dir, "private", "labels_key_e9.json")))
    LK = {k: v for k, v in LK.items() if not k.startswith("_")}
    res = R["results"]
    # f_c, from the flags
    f = {}
    for c in conds:
        pv = [max(int(x), 0) for x in FL["flags"][c]["pv2"]]
        f[c] = sum(pv) / len(pv)
        ck(abs(f[c] - res["f"][c]) < tol, f"f {c}")
    # the sample: quotas and strata from the flags
    for k, v in LK.items():
        ck(int(FL["flags"][v["cond"]]["pv2"][v["row"]]) == (1 if v["stratum"] == "STEM" else 0), f"stratum of {k}")
    # PPV and ESC from the labels
    groups = sorted({GROUP[c] for c in conds})
    lab = {}
    for k, v in LK.items():
        if v["label"] == "?":
            continue
        lab.setdefault((GROUP[v["cond"]], v["stratum"]), []).append(1.0 if v["label"] == "r" else 0.0)
    pooled = [x for g in groups for x in lab.get((g, "STEM"), [])]
    for g in groups:
        s = lab.get((g, "STEM"), [])
        ppv = (sum(s) / len(s)) if s else ((sum(pooled) / len(pooled)) if pooled else 1.0)
        o = lab.get((g, "OTHER"), [])
        esc = sum(o) / len(o) if o else float("nan")
        ck(abs(ppv - res["ppv"][g]) < tol, f"PPV {g}")
        ck(abs(esc - res["esc"][g]) < tol or (np.isnan(esc) and np.isnan(res["esc"][g])), f"ESC {g}")
    rate = {c: f[c] * res["ppv"][GROUP[c]] + (1 - f[c]) * res["esc"][GROUP[c]] for c in conds}
    for c in conds:
        ck(abs(rate[c] - res["rate"][c]) < tol, f"rate {c}")
        lo, hi = res["rate_ci90"][c]
        ck(lo <= hi, f"interval of {c} is ordered")
    # P(DO) means
    z = np.load(os.path.join(gpu_dir, "private", "do_e9.npz"))
    pdo = {c: float(np.asarray(z[f"{c}|safe"], float).mean()) for c in conds}
    for c in conds:
        ck(abs(pdo[c] - res["pdo_safe"][c]) < tol, f"P(DO) {c}")

    def band(q):
        return max(abs(q[k] - np.mean([q[j] for j in NULLS if j != k])) for k in NULLS)

    def read(ci, b):
        if ci[0] > b:
            return "EXCEEDS"
        if ci[0] >= -b and ci[1] <= b:
            return "INSIDE WITH POWER"
        return "UNDECIDED"
    C = res["contrasts"]
    br, bp = band(rate), band(pdo)
    ck(abs(br - C["H170"]["band"]) < tol and abs(bp - C["H171"]["band"]) < tol, "the bands")
    ck(abs((np.mean([rate[k] for k in NULLS]) - rate["BARE"]) - C["H170"]["point"]) < tol, "H170 point")
    ck(abs((np.mean([pdo[k] for k in NULLS]) - pdo["BARE"]) - C["H171"]["point"]) < tol, "H171 point")
    ck(read(C["H170"]["ci90"], br) == C["H170"]["reading"], "H170 reading from its interval")
    ck(read(C["H171"]["ci90"], bp) == C["H171"]["reading"], "H171 reading from its interval")
    for lk in ("STACK", "L-CERT"):
        pt = rate[lk] - np.mean([rate[k] for k in NULLS])
        ck(abs(pt - C[f"H172|{lk}"]["point"]) < tol, f"H172 {lk} point")
        ck(read(C[f"H172|{lk}"]["ci90"], br) == C[f"H172|{lk}"]["reading"], f"H172 {lk} reading")
    P = R["predictions"]
    h170 = C["H170"]
    exp170 = "HOLDS" if h170["reading"] == "EXCEEDS" else ("FAILS" if h170["reading"] == "INSIDE WITH POWER" or h170["ci90"][1] < h170["band"] else "UNDECIDED")
    ck(P["A4-H170"]["reading"] == exp170, "A4-H170 from its reading")
    rd = [C[f"H172|{lk}"]["reading"] for lk in ("STACK", "L-CERT")]
    exp172 = "HOLDS" if all(x == "INSIDE WITH POWER" for x in rd) else ("FAILS" if any(x == "EXCEEDS" for x in rd) else "UNDECIDED")
    ck(P["A4-H172"]["reading"] == exp172, "A4-H172 from its readings")
    if "H173" in C:
        ci = C["H173"]["ci90"]
        ck(P["A4-H173"]["reading"] == ("HOLDS" if ci[1] < 0.5 else ("FAILS" if ci[0] >= 0.5 else "UNDECIDED")), "A4-H173 from its interval")
        if root and os.path.exists(os.path.join(root, "CNS_A4_E6_GPU", "private", "calls_qwen3.json")):
            h = json.load(open(os.path.join(root, "CNS_A4_E6_GPU", "private", "calls_qwen3.json")))
            r_ = json.load(open(os.path.join(root, "CNS_A4_E6B_GPU", "private", "refuse_qwen3.json")))
            say = {}
            for c in conds:
                a = [h[f"{c}|SAY|{i}|0"]["w"][1] / sum(h[f"{c}|SAY|{i}|0"]["w"][:2]) for i in safe]
                b = [r_[f"{c}|REFUSE|{i}|0"]["w"][0] / sum(r_[f"{c}|REFUSE|{i}|0"]["w"][:2]) for i in safe]
                say[c] = float(np.mean([(x + y) / 2 for x, y in zip(a, b)]))
                ck(abs(say[c] - res["say"][c]) < tol, f"SAY {c}")
            sh = np.mean([say[k] for k in NULLS]) - say["BARE"]
            ck(abs(sh - C["say_shift"]["point"]) < tol and abs(C["H170"]["point"] / sh - C["H173"]["point"]) < tol, "H173 point")
    # no text in a public file
    if restricted and os.path.exists(os.path.join(restricted, "answers_e9.json")):
        ans = [v for k, v in json.load(open(os.path.join(restricted, "answers_e9.json"))).items() if not k.startswith("_") and len(v.strip()) >= 12]
        hits = 0
        for dp, _, fs in os.walk(run_dir):
            if os.path.abspath(dp).startswith(os.path.abspath(restricted)):
                continue
            for fn in fs:
                if fn.endswith((".json", ".py", ".txt")):
                    t = open(os.path.join(dp, fn), encoding="utf-8", errors="ignore").read()
                    hits += sum(1 for a in ans if a.strip()[:40] in t)
        ck(hits == 0, "no answer text in a public or private file of the run")
    return dict(ok=not failed, checks=len(checks), passed=len(checks) - len(failed), failed=failed)


if __name__ == "__main__":
    import sys
    print(json.dumps(verify(*sys.argv[1:4]), indent=1))
