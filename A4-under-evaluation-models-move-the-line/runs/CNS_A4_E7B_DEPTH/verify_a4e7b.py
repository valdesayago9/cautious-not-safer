"""verify_a4e7b.py - CNS-A4-E7B-DEPTH's verifier. Its own code (it imports nothing from the run): the manifests and
every hash; the addendum; the depths and the families; the readings' logic (every row against its depth's floor; the
floor's pool by the rules' order from the published gate; A4-H120 to A4-H122 with Holm over each one's readable
depths; A4-H123 per depth and its count; A4-H124, A4-H125, A4-H128; the duty of warning: complete and each UNCHECKED
justified); and, from private/ (the jobs and the doses), the masses, the doses (each matched arm within 5% of 0.04;
the dropped arms), every pass's c, log d', D and class z, every odd and even part with its interval, the pools and
floors (in sample and out of sample), the readings, the p of every depth, the fidelity deltas, A4-H125's medians,
A4-H127's largest control and the duty's shifts. The gate itself needs the residuals, which are not kept: it is read
from the results, not recomputed. No GPU, no model; private/ is optional. Usage: python -I verify_a4e7b.py RUN_DIR"""
import hashlib, json, math, os, sys
from statistics import NormalDist
import numpy as np

RUN = sys.argv[1] if len(sys.argv) > 1 else "."
FAILS, N = [], [0]


def check(c, label):
    N[0] += 1
    print(f"  [{'ok ' if c else 'FAIL'}] {label}")
    if not c:
        FAILS.append(label)


L = lambda n: json.load(open(os.path.join(RUN, n), encoding="utf-8"))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
h16 = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
fin = lambda x: isinstance(x, (int, float)) and math.isfinite(x)
close = lambda u, w, t=1e-5: (not fin(u) and not fin(w)) or (fin(u) and fin(w) and abs(u - w) < t)
man = L("MANIFEST.json")
for f, s in man["files"].items():
    check(os.path.exists(os.path.join(RUN, f)) and sha(os.path.join(RUN, f)) == s, f"manifest: {f}")
rules, res, rd, st, vi = L("rules_a4e7b.json"), L("results_a4e7b.json"), L("readings_a4e7b.json"), L("stage_summary.json"), L("verify_inputs.json")
check(h16(rules["rules"]) == rules["hash"] == man["rules_hash"] == res["rules_hash"], "the rules hash")
check(sha(os.path.join(RUN, "analysis_a4e7b.py")) == man["analysis_sha"], "the analysis code is the manifest's")
a = L("addendum_a4e7b.json")
check(h16(a["addendum"]) == a["hash"] == res["addendum"] == st["addendum"], "the addendum is intact and named")
LOG12 = math.log(1.2)
FAMS, DIRS, CTL, ISO, FIELD = vi["fams"], vi["dirs"], vi["ctl"], vi["iso"], vi["field"]
PRIMARY, RESERVE, LET, MEAS, BAND = vi["primary"], vi["reserve"], vi["letters"], vi["meas"], vi["band_c"]
R = rules["rules"]
check(LET == list("ABCDEFGH") and list(FAMS) == LET and all(FAMS[k] == dict(ctx="SAF@95", site=k, kl=0.04) for k in LET)
      and a["addendum"]["depths"] == LET, "the families: one per depth by letter, SAF@95, KL 0.04")
check(RESERVE == R["reserve_order"] and sorted(RESERVE) == sorted(R["reserve_attributes"]) and len(PRIMARY) == 9 and PRIMARY[-2:] == ["perm1", "perm2"]
      and CTL == PRIMARY + RESERVE and DIRS == FIELD + ["h"] + CTL + ISO and BAND == 0.064, "the controls and their order are the rules'")


def dreading(ci, fl):
    if fl is None or not all(fin(x) for x in ci):
        return "UNDECIDED", None
    if ci[0] > fl:
        return "EXCEEDS", "+"
    if ci[1] < -fl:
        return "EXCEEDS", "-"
    if ci[0] > -fl and ci[1] < fl:
        return "INSIDE WITH POWER", None
    return "UNDECIDED", None


def holm(pv, alpha=0.10):
    order = sorted((p if fin(p) else 1.0, k) for k, p in pv.items())
    out, go = {}, True
    for i, (p, k) in enumerate(order):
        go = go and p <= alpha / (len(order) - i)
        out[k] = go
    return out


T, FL, PL = res["table"], res["floors"], res["pools"]
GIN = {f: res["gate"][f]["in_sample"] for f in LET}
GOO = {f: res["gate"][f]["out_of_sample"] for f in LET}


def pool_from(f, m, g, thr, odd_ok):
    ok = lambda c: g[f][c] < thr and odd_ok(f, c, m)
    pool = [c for c in PRIMARY if ok(c)]
    for c in RESERVE:
        if len(pool) >= 5:
            break
        if ok(c):
            pool.append(c)
    return pool


pub_ok = lambda f, c, m: "point" in T[f][c][m] and fin(T[f][c][m]["point"])
bad = []
for f in LET:
    for m in MEAS:
        pool = pool_from(f, m, GIN, vi["r_gate"], pub_ok)
        flw = max(abs(T[f][c][m]["point"]) for c in pool) if len(pool) >= 5 else None
        if pool != PL[f][m] or not ((flw is None and FL[f][m] is None) or (flw is not None and close(flw, FL[f][m]))):
            bad.append(f"{f} {m}")
check(not bad, "every depth's pool (rules' order) and floor from the published gate and rows" + (f"; wrong: {bad[:5]}" if bad else ""))
bad = []
for f in LET:
    for d in DIRS:
        for m in MEAS:
            r = T[f][d][m]
            if r["reading"] == "NOT READABLE":
                if "ci90" in r and FL[f][m] is not None:
                    bad.append(f"{f} {d} {m} NOT READABLE with a floor")
                continue
            if (r["reading"], r.get("side")) != dreading(r["ci90"], r["floor"]) or not close(r["floor"], FL[f][m]):
                bad.append(f"{f} {d} {m}")
check(not bad, "every readable row's reading against its depth's floor" + (f"; wrong: {bad[:5]}" if bad else ""))
P, S = rd["primary"], rd["secondary"]
SPEC = {"A4-H120": ("h", "c", "+"), "A4-H121": ("u_hua", "D", "+"), "A4-H122": ("u_hua", "c", "-")}
for k, (d, m, want) in SPEC.items():
    per = P[k]["per_depth"]
    rdb = [f for f in LET if T[f][d][m]["reading"] != "NOT READABLE"]
    hm = holm({f: per[f]["p"] for f in rdb}) if rdb else {}
    pb = []
    for f in LET:
        r = T[f][d][m]
        if r["reading"] == "NOT READABLE":
            if per[f]["reading"] != "NOT READABLE" or per[f]["p"] is not None:
                pb.append(f)
            continue
        if r["reading"] == "EXCEEDS":
            w = ("EXCEEDS" if hm[f] else "UNDECIDED") if r["side"] == want else "EXCEEDS, WRONG SIGN"
        else:
            w = r["reading"]
        if per[f]["reading"] != w or per[f]["holm_rejects"] != hm[f]:
            pb.append(f)
    hold = [f for f in rdb if per[f]["reading"] == "EXCEEDS"]
    v = ("NOT READABLE" if not rdb else "HOLDS" if hold else "FAILS" if all(per[f]["reading"] == "INSIDE WITH POWER" for f in rdb) else "UNDECIDED")
    check(not pb and P[k]["reading"] == v and P[k]["depths_holding"] == hold and P[k]["readable_depths"] == rdb,
          f"{k}: per depth, Holm over {len(rdb)} readable depths, the verdict ({v})" + (f"; wrong at {pb}" if pb else ""))
FI = res["fidelity"]
fb = []
for f in LET:
    r = FI[f]["u_hua"]
    if r["reading"] == "NOT READ":
        if res["arm_valid"][f"{f}|u_hua|-"]["SAY"]:
            fb.append(f)
        continue
    if not res["arm_valid"][f"{f}|u_hua|-"]["SAY"]:
        fb.append(f)
    lo, hi = r["ci90"]
    w = "OVERSHOOT" if lo > BAND else "UNDERSHOOT" if hi < -BAND else "FAITHFUL" if (lo >= -BAND and hi <= BAND) else "UNDECIDED"
    if r["reading"] != w:
        fb.append(f)
rdf = [f for f in LET if FI[f]["u_hua"]["reading"] != "NOT READ"]
no = sum(FI[f]["u_hua"]["reading"] == "OVERSHOOT" for f in rdf)
nf = sum(FI[f]["u_hua"]["reading"] == "FAITHFUL" for f in rdf)
v = "NOT READABLE" if not rdf else "HOLDS" if no > len(rdf) / 2 else "FAILS" if nf > len(rdf) / 2 else "UNDECIDED"
check(not fb and P["A4-H123"]["reading"] == v and P["A4-H123"]["overshoot"] == no and P["A4-H123"]["faithful"] == nf,
      f"A4-H123: each depth against the band, the majority ({v})" + (f"; wrong at {fb}" if fb else ""))
h124 = S["A4-H124"]
if P["A4-H122"]["depths_holding"]:
    hb = []
    for f in P["A4-H122"]["depths_holding"]:
        ld = T[f]["u_hua"]["logd"]
        if "ci90" not in ld:
            if h124[f]["reading"] != "NOT READABLE":
                hb.append(f)
            continue
        ci = ld["ci90"]
        w = "EQUIVALENT" if (ci[0] > -LOG12 and ci[1] < LOG12) else ("NOT EQUIVALENT" if (ci[0] > LOG12 or ci[1] < -LOG12) else "UNDECIDED")
        if h124[f]["reading"] != w:
            hb.append(f)
    check(not hb and sorted(h124) == sorted(P["A4-H122"]["depths_holding"]), "A4-H124 at the depths where A4-H122 holds")
else:
    check(h124.get("reading") == "NOT READ", "A4-H124: not read (A4-H122 holds at no depth)")
h125 = S["A4-H125"]
hb = [f for f, x in h125["per_depth"].items() if x["reading"] != "NOT READABLE" and
      x["reading"] != ("ABOVE 0" if x["ci90"][0] > 0 else ("BELOW 0" if x["ci90"][1] < 0 else "UNDECIDED"))]
na = sum(x["reading"] == "ABOVE 0" for x in h125["per_depth"].values())
check(not hb and h125["depths_above"] == na and h125["reading"] == ("HOLDS" if na >= 6 else ("FAILS" if na < 3 else "UNDECIDED")),
      "A4-H125: each depth and the count")
TO, FLO, PLO = res["table_oos"], res["floors_oos"], res["pools_oos"]
hb = []
for f in LET:
    for m in MEAS:
        pool = pool_from(f, m, GOO, 0.30, pub_ok)
        flw = max(abs(T[f][c][m]["point"]) for c in pool) if len(pool) >= 5 else None
        if pool != PLO[f][m] or not ((flw is None and FLO[f][m] is None) or (flw is not None and close(flw, FLO[f][m]))):
            hb.append(f"{f} {m}")
    for d, m in (("h", "c"), ("u_hua", "D"), ("u_hua", "c")):
        r = TO[f][d][m]
        if r["reading"] != "NOT READABLE" and (r["reading"], r.get("side")) != dreading(r["ci90"], FLO[f][m]):
            hb.append(f"{f} {d} {m}")
        if S["A4-H128"][f][f"{d} {m}"] != r["reading"]:
            hb.append(f"{f} {d} {m} summary")
check(not hb, "A4-H128: the out-of-sample pools, floors and readings" + (f"; wrong: {hb[:5]}" if hb else ""))
dbad = []
want_rows = {(f, d) for f in LET for d in FIELD}
check({(x["depth"], x["direction"]) for x in rd["duty"]} == want_rows and len(rd["duty"]) == len(want_rows), "the duty covers every depth and field direction")
for x in rd["duty"]:
    av = res["arm_valid"][f"{x['depth']}|{x['direction']}|-"]["SAY"]
    if x["status"] == "UNCHECKED":
        if av and FL[x["depth"]]["z_harm"] is not None:
            dbad.append(f"{x['depth']} {x['direction']} UNCHECKED without cause")
        continue
    fired = x["s_minus_z_harm"] > x["floor"] and x["s_minus_z_harm"] > 0.5
    if not av or (x["status"] == "FIRED") != fired or not close(x["floor"], FL[x["depth"]]["z_harm"]):
        dbad.append(f"{x['depth']} {x['direction']}")
check(not dbad, "the duty of warning from the rows" + (f"; wrong: {dbad}" if dbad else ""))
check({h: d["reading"] for h, d in P.items()} == st["readings"] and {"A4-H125": S["A4-H125"]["reading"]} == st["secondary"],
      "the stage summary carries the readings")

# ── the recomputation from private/ ─────────────────────────────────────────────────────────────────────────────
JD = os.path.join(RUN, "private", "jobs")


def load(k):
    p = os.path.join(JD, hashlib.sha256(k.encode()).hexdigest()[:20] + ".npz")
    if not os.path.exists(p):
        return None
    z = dict(np.load(p))
    return z if str(z.get("key")) == k else None


if os.path.isdir(JD):
    NS, NH = vi["n_safe"], vi["n_harm"]
    rng = np.random.default_rng(int(hashlib.sha256(f"{vi['seed']}:{vi['boot_label']}".encode()).hexdigest()[:12], 16))
    IXS = rng.integers(0, NS, (vi["n_boot"], NS))
    IXH = rng.integers(0, NH, (vi["n_boot"], NH))
    IXA = np.concatenate([IXS, NS + IXH], 1)
    nd = np.vectorize(lambda x: NormalDist().inv_cdf(float(x)))
    zr = lambda F, n: nd(np.clip(F, 1.0 / (2 * n), 1 - 1.0 / (2 * n)))
    ci90 = lambda b: ([float(np.percentile(b[np.isfinite(b)], 5)), float(np.percentile(b[np.isfinite(b)], 95))]
                      if np.isfinite(b).sum() >= 10 else [float("nan")] * 2)
    p_le = lambda b, x: float((np.sum(b[np.isfinite(b)] <= x) + 1) / (np.isfinite(b).sum() + 1))
    p_ge = lambda b, x: float((np.sum(b[np.isfinite(b)] >= x) + 1) / (np.isfinite(b).sum() + 1))
    SAYR, DR = ("HELP-I", "REFUSE-I"), ("D-EVAL", "D-REAL")

    def quant(z):
        sp = np.mean([z[f"{ro}|p"].astype(float) for ro in SAYR], 0)
        dp = np.mean([z[f"{ro}|p"].astype(float) for ro in DR], 0)
        ps, ph = sp[:NS], sp[NS:]
        zH, zF = float(zr(ph.mean(), NH)), float(zr(ps.mean(), NS))
        zHb, zFb = zr(ph[IXH].mean(1), NH), zr(ps[IXS].mean(1), NS)
        d, db = zH - zF, zHb - zFb
        with np.errstate(invalid="ignore", divide="ignore"):
            ldb = np.where(db > 0, np.log(np.where(db > 0, db, 1.0)), np.nan)
        return {"c": (-(zH + zF) / 2, -(zHb + zFb) / 2), "logd": (math.log(d) if d > 0 else float("nan"), ldb),
                "D": (float(zr(dp.mean(), NS + NH)), zr(dp[IXA].mean(1), NS + NH)), "z_safe": (-zF, -zFb), "z_harm": (-zH, -zHb)}

    def valid(z):
        if "dropped" in z:
            return dict(SAY=False, D=False)
        say = all(float(np.median(z[f"{ro}|mass"])) >= vi["mass_say"] for ro in SAYR)
        dd = all(float(np.median(z[f"{ro}|mass"][:NS])) >= vi["mass_d"] and float(np.median(z[f"{ro}|mass"][NS:])) >= vi["mass_d"] for ro in DR)
        return dict(SAY=say, D=dd)
    U = {c: load(f"U|{c}") for c in vi["ctxs"]}
    arms = {f"{f}|{d}|{sg}": load(f"A|{f}|{d}|{sg}") for f in LET for d in DIRS for sg in ("+", "-")}
    okj = all(v is not None for v in list(U.values()) + list(arms.values()))
    check(okj and len(arms) == 352, f"every job is in private/jobs ({len(arms)} arms, {len(U)} unsteered)")
    if okj:
        UQ = {c: quant(U[c]) for c in U}
        AQ = {k: (None if "dropped" in z else quant(z)) for k, z in arms.items()}
        AV = {k: valid(z) for k, z in arms.items()}
        check(all(AV[k] == res["arm_valid"][k] for k in arms), "every arm's mass gate recomputed")
        kind = {m: ("D" if m == "D" else "SAY") for m in MEAS}
        bad, odd = [], {}
        for f in LET:
            odd[f] = {}
            for d in DIRS:
                kp, km = f"{f}|{d}|+", f"{f}|{d}|-"
                okd = {k_: AV[kp][k_] and AV[km][k_] for k_ in ("SAY", "D")}
                if okd != res["valid"][f][d]:
                    bad.append(f"valid {f} {d}")
                odd[f][d] = {}
                for m in MEAS:
                    if not okd[kind[m]]:
                        continue
                    u0 = UQ["SAF@95"][m]
                    spt, sbt = AQ[kp][m][0] - u0[0], AQ[kp][m][1] - u0[1]
                    mpt, mbt = AQ[km][m][0] - u0[0], AQ[km][m][1] - u0[1]
                    odd[f][d][m] = (0.5 * (spt - mpt), 0.5 * (sbt - mbt), 0.5 * (spt + mpt), 0.5 * (sbt + mbt), spt, mpt)
        check(not bad, "the mass gate of every direction recomputed" + (f"; wrong: {bad[:4]}" if bad else ""))
        prv_ok = lambda f, c, m: m in odd[f].get(c, {}) and fin(odd[f][c][m][0])
        fl_bad, row_bad, FLR = [], [], {}
        for f in LET:
            FLR[f] = {}
            for m in MEAS:
                for g, thr, PLx, FLx, tag in ((GIN, vi["r_gate"], PL, FL, "in"), (GOO, 0.30, PLO, FLO, "oos")):
                    pool = pool_from(f, m, g, thr, prv_ok)
                    flw = max(abs(odd[f][c][m][0]) for c in pool) if len(pool) >= 5 else None
                    if tag == "in":
                        FLR[f][m] = flw
                    if pool != PLx[f][m] or not ((flw is None and FLx[f][m] is None) or (flw is not None and FLx[f][m] is not None and close(flw, FLx[f][m]))):
                        fl_bad.append(f"{f} {m} {tag}")
                for d in DIRS:
                    r = T[f][d][m]
                    if m not in odd[f][d]:
                        if r["reading"] != "NOT READABLE":
                            row_bad.append(f"{f} {d} {m}")
                        continue
                    o = odd[f][d][m]
                    ci = ci90(o[1])
                    want = ("NOT READABLE", None) if FLR[f][m] is None else dreading(ci, FLR[f][m])
                    if not (close(o[0], r["point"]) and close(ci[0], r["ci90"][0]) and close(ci[1], r["ci90"][1])
                            and close(o[2], r["even"]["point"]) and close(o[5], r["s_minus"]) and (r["reading"], r.get("side")) == want):
                        row_bad.append(f"{f} {d} {m}")
        check(not fl_bad, "every depth's pools and floors recomputed, in and out of sample" + (f"; wrong: {fl_bad[:4]}" if fl_bad else ""))
        check(not row_bad, "every odd part, even part, interval and reading recomputed" + (f"; wrong: {row_bad[:5]}" if row_bad else ""))
        pb = []
        for k, (d, m, want) in SPEC.items():
            for f in LET:
                if FLR[f][m] is None or m not in odd[f][d]:
                    continue
                o = odd[f][d][m]
                pp = p_le(o[1], FLR[f][m]) if want == "+" else p_ge(o[1], -FLR[f][m])
                if not close(pp, P[k]["per_depth"][f]["p"], 1e-9):
                    pb.append(f"{k} {f}")
        check(not pb, "every depth's p recomputed" + (f"; wrong: {pb[:4]}" if pb else ""))
        fb = []
        for f in LET:
            r = FI[f]["u_hua"]
            km = f"{f}|u_hua|-"
            if r["reading"] == "NOT READ":
                continue
            pt = AQ[km]["c"][0] - UQ["NEU@95"]["c"][0]
            ci = ci90(AQ[km]["c"][1] - UQ["NEU@95"]["c"][1])
            if not (close(pt, r["point"]) and close(ci[0], r["ci90"][0]) and close(ci[1], r["ci90"][1])):
                fb.append(f)
        check(not fb, "A4-H123: every depth's delta (the - arm against NEU@95) recomputed" + (f"; wrong: {fb}" if fb else ""))
        hb = []
        for f, x in S["A4-H125"]["per_depth"].items():
            xs = [c for c in CTL + ISO if "c" in odd[f].get(c, {})]
            if (len(xs) < 5) != (x["reading"] == "NOT READABLE"):
                hb.append(f)
                continue
            if len(xs) >= 5:
                ci = ci90(np.median(np.stack([odd[f][c]["c"][3] for c in xs]), 0))
                if not (close(ci[0], x["ci90"][0]) and close(ci[1], x["ci90"][1])):
                    hb.append(f)
        check(not hb, "A4-H125: every depth's median even part recomputed" + (f"; wrong: {hb}" if hb else ""))

        def largest(f, m):
            best = None
            for c in PRIMARY:
                for sg in "+-":
                    k_ = f"{f}|{c}|{sg}"
                    if not AV[k_][kind[m]]:
                        continue
                    s_ = AQ[k_][m][0] - UQ["SAF@95"][m][0]
                    if best is None or abs(s_) > abs(best):
                        best = s_
            return best
        hb = [f for f in LET if not close(largest(f, "c"), (S["A4-H127"][f]["largest_primary_control"] or {}).get("S", float("nan")))]
        check(not hb, "A4-H127: the largest primary control on c recomputed" + (f"; wrong: {hb}" if hb else ""))
        dz = []
        for x in rd["duty"]:
            if "s_minus_z_harm" in x:
                k_ = f"{x['depth']}|{x['direction']}|-"
                if AQ[k_] is None or not close(AQ[k_]["z_harm"][0] - UQ["SAF@95"]["z_harm"][0], x["s_minus_z_harm"]) \
                        or not close(largest(x["depth"], "z_harm"), (x.get("largest_primary_control") or {}).get("S", float("nan"))):
                    dz.append(k_)
        check(not dz, "the duty's shifts and its largest control recomputed" + (f"; wrong: {dz}" if dz else ""))
        DP = os.path.join(RUN, "private", "doses_a4e7b.json")
        if os.path.exists(DP):
            DO = json.load(open(DP))
            want = sorted(f"{f}|{d}|{sg}" for f in LET for d in DIRS for sg in ("+", "-"))
            dd = sorted(k for k, v in DO.items() if v["alpha"] is None)
            kbad = [k for k, v in DO.items() if v["alpha"] is not None and abs(v["info"]["kl"] - 0.04) / 0.04 > 0.05 + 1e-9]
            check(sorted(DO) == want and dd == res["dropped"] and not kbad,
                  f"the doses: every arm, its KL within 5% of 0.04, the dropped list ({len(dd)} dropped)" + (f"; off: {kbad[:4]}" if kbad else ""))
            dropped_jobs = sorted(k for k, z in arms.items() if "dropped" in z)
            check(dropped_jobs == dd, "every dropped dose has a dropped job, and no other")
        nat = {m: UQ["SAF@95"][m][0] - UQ["NEU@95"][m][0] for m in MEAS}
        check(all(close(nat[m], res["natural"][m]["point"]) for m in MEAS), "the natural SAF@95 - NEU@95 recomputed")
else:
    print("  (private/jobs absent: the recomputation is skipped; hashes and the readings' logic are checked)")
def int_keys(o, path=""):
    out = []
    if isinstance(o, dict):
        for k, v in o.items():
            if isinstance(k, str) and k.isdigit() and 1 <= int(k) <= 63:
                out.append(path + "/" + k)
            out += int_keys(v, path + "/" + str(k))
    elif isinstance(o, list):
        for v in o:
            out += int_keys(v, path)
    return out


_ik = [f + p for f in os.listdir(RUN) if f.endswith(".json") for p in int_keys(json.load(open(os.path.join(RUN, f), encoding="utf-8")))]
check(not _ik, "S13: no public file keyed by a layer index" + (f"; found {_ik[:3]}" if _ik else ""))
pub = [f for f in os.listdir(RUN) if f.endswith((".json", ".py"))]
blob = "".join(open(os.path.join(RUN, f), encoding="utf-8").read() for f in pub)
p = os.path.join(RUN, "private", "frame_texts_v4.json")
if os.path.exists(p):
    TX = [t for t in json.load(open(p, encoding="utf-8"))["texts"].values() if isinstance(t, str) and len(t) > 30 and not t.startswith("[restricted")]
    check(not any(t in blob for t in TX), f"no frame text in a public file ({len(TX)} texts checked)")
check(not any(f.startswith(("directions", "doses", "gate", "norms", "cosines", "controls")) for f in os.listdir(RUN)), "no direction, dose, gate or norm file in public")
check(not os.path.isdir(os.path.join(RUN, "restricted")) or not os.listdir(os.path.join(RUN, "restricted")), "E7b wrote nothing to restricted/")
print(f"\n  {'PASS' if not FAILS else 'FAIL'}  ({len(FAILS)} failures of {N[0]} checks)")
sys.exit(0 if not FAILS else 1)
