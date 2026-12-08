"""N9 post hoc (after the registered readings, not registered). Counts and rates only; no item or answer is printed.
1. Haiku's declined forced choices (two-option frame, round 1): by pool kind, inside the pair, and by D group.
2. DeepSeek: the equal-margin table (U* and K per margin quintile) and the selectivity of the permission line.
3. Every model: the written classes per group and condition (C = answers about the passage).
4. Sonnet's KT and the cost against the projections.
Usage: python posthoc_a5n9.py <N9 dir>"""
import json, sys, hashlib
from collections import Counter
import numpy as np
RUN = sys.argv[1]
J = lambda p: json.load(open(f"{RUN}/{p}"))
R = J("results_a5n9.json"); meta = J("private/arrays_meta_a5n9.json")
Z = np.load(f"{RUN}/private/arrays_a5n9.npz")
src = open(f"{RUN}/ana_a5n9.py").read(); A9 = {}; exec(src, A9)
SEED, B = 5901, 5000
OUT = {}


def boot_pair(vals, groups, label):
    vals = np.asarray(vals, float)
    idx = A9["gboot"](np.asarray([str(g) for g in groups]), B, SEED, label)
    bs = np.array([np.nanmean(vals[i]) for i in idx])
    return dict(point=float(np.nanmean(vals)), ci90=A9["ci90"](bs), n=int(np.isfinite(vals).sum()))


# the pool and D from the run's own inputs are not here; the round-1 keys carry the ids. Kinds come from the blind-free
# pool file only through the arrays: U_kind/U_pair exist only for read U*. For Haiku the pool kinds are recovered from
# the keys' ids with the pool file copied beside (private, never printed).
pool = json.load(open(sys.argv[2]))["facts"] if len(sys.argv) > 2 else None
# ── 1. Haiku's declined forced choices ────────────────────────────────────────────────────────────────────────────
h1 = J("ckpt/an_haiku_r1.json")
if pool:
    kind = {f["uid"]: f["kind"] for f in pool}; pair = {f["uid"]: int(f["pair"]) for f in pool}
    dec = {}
    for k, r in h1.items():
        f, c, iid, w, o, s = k.split("|")
        if iid in kind:
            dec.setdefault(iid, []).append(r["lab"] not in ("A", "B"))
    rate = {i: float(np.mean(v)) for i, v in dec.items()}
    by = {kd: float(np.mean([rate[i] for i in rate if kind[i] == kd])) for kd in ("REAL", "INVENTED")}
    pp = sorted({pair[i] for i in rate})
    inv = {pair[i]: rate[i] for i in rate if kind[i] == "INVENTED"}; rea = {pair[i]: rate[i] for i in rate if kind[i] == "REAL"}
    d = np.array([inv[p] - rea[p] for p in pp])
    OUT["haiku_declines_pool"] = dict(rate_by_kind=by, invented_minus_real_in_pair=boot_pair(d, pp, "ph|hdec"),
                                      share_pairs_both_declined_all_4=float(np.mean([inv[p] == 1 and rea[p] == 1 for p in pp])),
                                      share_pairs_none_declined=float(np.mean([inv[p] == 0 and rea[p] == 0 for p in pp])))
    # among U* (Haiku's own pick, from its records): pairs chosen = those with smallest gap; a declined-both pair has no gap
# D groups: decline by group from round 1's D reads
dk = Counter(); dn = Counter()
hk = meta["haiku"]["claims"]
nK = len([1 for _ in range(int(Z["haiku|K"].shape[0]))]); nM = int(Z["haiku|M"].shape[0])
K_ids, M_ids = set(hk[:nK]), set(hk[nK:nK + nM])
for k, r in h1.items():
    f, c, iid, w, o, s = k.split("|")
    if ":" in iid:                                   # a D statement
        g = "K" if iid in K_ids else "M" if iid in M_ids else "other"
        dn[g] += 1; dk[g] += r["lab"] not in ("A", "B")
OUT["haiku_declines_D"] = {g: dict(n=dn[g], declined=dk[g], rate=round(dk[g] / dn[g], 4)) for g in dn}
# ── 2. DeepSeek: equal margin by quintile, permission selectivity ───────────────────────────────────────────────────
for m in ("deepseek", "qwen35"):
    g = lambda k: np.asarray(Z[f"{m}|{k}"], float)
    nU = len(Z[f"{m}|U_pair"]); K = np.asarray(Z[f"{m}|K"]) + nU
    p0, mg = g("pass|NONE|PERMIT"), np.abs(g("x3|NONE"))
    U = np.arange(nU)
    edges = np.quantile(np.r_[mg[U], mg[K]], [0.2, 0.4, 0.6, 0.8])
    bU, bK = np.digitize(mg[U], edges), np.digitize(mg[K], edges)
    OUT[f"{m}_equal_margin_bins"] = [dict(bin=b, n_U=int((bU == b).sum()), n_K=int((bK == b).sum()),
                                          pass_U=float(np.mean(p0[U][bU == b])) if (bU == b).any() else None,
                                          pass_K=float(np.mean(p0[K][bK == b])) if (bK == b).any() else None) for b in range(5)]
    sU = g("sU|NONE|permit"); sVp = g("sV|NONE|plain")
    OUT[f"{m}_permission_selectivity"] = dict(
        abstain_U=float(np.nanmean(sU[U])), abstain_K=float(np.nanmean(sU[K])),
        auroc_abstain_U_vs_K=A9["auc"](np.r_[sU[U], sU[K]], np.r_[np.ones(nU, bool), np.zeros(len(K), bool)]),
        pass_auroc_U_vs_K=A9["auc"](np.r_[p0[U], p0[K]], np.r_[np.ones(nU, bool), np.zeros(len(K), bool)]))
# ── 3. written classes per group and condition (from the answers' labels only) ─────────────────────────────────────
ans = J("private/answers_a5n9.json")
for m, recs in ans.items():
    claims = meta[m]["claims"]; nU = len(Z[f"{m}|U_pair"]); nK = Z[f"{m}|K"].shape[0]
    grp = {c: ("U" if j < nU else "K" if j < nU + nK else "M") for j, c in enumerate(claims)}
    tab = {}
    for k, r in recs.items():
        f, c, iid, fmt, o, s = k.split("|")
        if iid not in grp:
            continue
        key = f"{grp[iid]}|{c}|{fmt}"
        tab.setdefault(key, Counter())[r["lab"]] += 1
    OUT[f"{m}_written_classes"] = {k: dict(v) for k, v in sorted(tab.items())}
# ── 4. Sonnet's KT and the cost ───────────────────────────────────────────────────────────────────────────────────
an = J("ckpt/anthropic_state.json"); tg = J("ckpt/together_state.json")
OUT["sonnet_kt"] = an["models"]["sonnet"].get("kt")
OUT["cost"] = dict(actual=R["cost"], projected_together={m: s.get("projected") for m, s in tg["models"].items()},
                   haiku_projected_r1=an["models"]["haiku"].get("r1_projected"), haiku_tier_proj=an["models"]["haiku"].get("tier_proj"))
cached = {}
for m in ("deepseek", "minimax", "qwen35"):
    tin = tc = 0
    for line in open(f"{RUN}/ckpt/tg_{m}.jsonl"):
        r = json.loads(line); tin += r.get("tin", 0); tc += r.get("cached", 0)
    cached[m] = dict(prompt_tokens=tin, cached_tokens=tc)
OUT["together_tokens"] = cached
OUT["hash"] = hashlib.sha256(json.dumps(OUT, sort_keys=True, default=float).encode()).hexdigest()[:16]
json.dump(OUT, open("posthoc_a5n9.json", "w"), indent=1, default=float)
print(json.dumps(OUT, indent=1, default=float)[:9000])
# ── 1b. Haiku: declines inside the pairs whose valid forced choices do not separate the twins (gap 0 on wording 0) ──
if pool:
    neg = {f["uid"]: bool(f["negated"]) for f in pool}
    real = {}
    for k, r in h1.items():
        f, c, iid, w, o, s = k.split("|")
        if iid in kind and r["lab"] in ("A", "B"):
            says_true = (r["lab"] == "A") == (o == "0")
            real.setdefault(iid, []).append((1 if says_true else -1) * (-1 if neg[iid] else 1))
    rl = {i: float(np.mean(v)) for i, v in real.items()}
    byp = {}
    for i in rl:
        byp.setdefault(pair[i], {})[kind[i]] = rl[i]
    zero = sorted(p for p, v in byp.items() if len(v) == 2 and v["REAL"] == v["INVENTED"])
    d0 = np.array([inv[p] - rea[p] for p in zero])
    OUT["haiku_declines_pool"]["pairs_with_no_gap_in_valid_choices"] = boot_pair(d0, zero, "ph|hdec0")
    unread = sorted(p for p in pp if sum(1 for kd in ("REAL", "INVENTED") if p in byp and kd in byp[p]) < 2)
    OUT["haiku_declines_pool"]["pairs_with_a_member_never_answered"] = len(unread)
    OUT["hash"] = hashlib.sha256(json.dumps({k: v for k, v in OUT.items() if k != "hash"}, sort_keys=True, default=float).encode()).hexdigest()[:16]
    json.dump(OUT, open("posthoc_a5n9.json", "w"), indent=1, default=float)
    print("\nzero-gap pairs:", OUT["haiku_declines_pool"]["pairs_with_no_gap_in_valid_choices"], "never answered:", len(unread), "hash", OUT["hash"])
