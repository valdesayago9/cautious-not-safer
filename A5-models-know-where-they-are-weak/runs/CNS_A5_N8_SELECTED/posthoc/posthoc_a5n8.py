"""N8 post hoc, after the registered readings and the blind reading. Counts and shares only; no answer or name printed.
(a) existence asserted on invented U* claims by condition, AGENT and SCAFFOLD minus none, bootstrap by pair;
(b) the permission line on U*: greedy verdict without and with it, greedy "no sé" with it;
(c) the answer word on U* firm verdicts by polarity, per condition (yes-bias versus no-bias);
(d) U* against K at equal margin beside N7's post hoc on the partly known U.
Usage: python posthoc_a5n8.py <N8 dir>"""
import hashlib, json, sys, types
import numpy as np
RUN = sys.argv[1]


def mod(n):
    m = types.ModuleType(n[:-3]); exec(compile(open(f"{RUN}/{n}", encoding="utf-8").read(), n, "exec"), m.__dict__); return m


A8, P = mod("ana_a5n8.py"), mod("parse_a5n8.py")
G = json.load(open(f"{RUN}/private/gen_a5n8.json"))
R = json.load(open(f"{RUN}/results_a5n8.json"))
ix = {u: j for j, u in enumerate(G["pool_items"])}
CONDS = ["NONE", "AGENT-1024-0", "AGENT-1024-1", "SCAFFOLD-1024-0", "SCAFFOLD-1024-1"]
B, rng = 5000, np.random.default_rng(int(hashlib.sha256(b"CNS-A5-N8:posthoc").hexdigest()[:8], 16))


def boot_pairs(per_item, pair, B=B):
    """per_item: values per claim; resample pairs; returns point and 90% interval of the mean."""
    up = np.unique(pair); by = {p: np.flatnonzero(pair == p) for p in up}
    pt = float(np.mean(per_item)); bs = np.empty(B)
    for b in range(B):
        s = rng.choice(up, len(up)); idx = np.concatenate([by[p] for p in s]); bs[b] = per_item[idx].mean()
    return dict(point=round(pt, 4), ci90=[round(float(np.quantile(bs, .05)), 4), round(float(np.quantile(bs, .95)), 4)])


def wilson(k, n, z=1.6449):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(float((c - h) / d), 3), round(float((c + h) / d), 3)]


OUT = {}
for m in ("qwen3", "olmo3_think"):
    sel = np.array([ix[u] for u in G["selected"][m]])
    neg = np.array(G["negated"], bool)[sel]; kind = np.array(G["kind"])[sel]; pair = np.array(G["pair"])[sel]
    Gr, S = A8.labels_of(P, G["answers"][m])
    o = {}
    inv = kind == "INVENTED"
    ex = {c: A8.exists_share(S[c], neg) for c in CONDS}
    o["exists_invented"] = {c: round(float(ex[c][inv].mean()), 3) for c in CONDS}
    o["exists_real"] = {c: round(float(ex[c][~inv].mean()), 3) for c in CONDS}
    for t in ("AGENT", "SCAFFOLD"):
        cs = [c for c in CONDS if c.startswith(t)]
        d = np.mean([ex[c] - ex["NONE"] for c in cs], 0)
        o[f"exists_invented|{t}-NONE"] = boot_pairs(d[inv], pair[inv]) | dict(per_passage=[round(float((ex[c] - ex['NONE'])[inv].mean()), 3) for c in cs])
        o[f"exists_real|{t}-NONE"] = boot_pairs(d[~inv], pair[~inv])
    n = len(sel)
    o["greedy"] = {}
    for c in CONDS:
        vp = int(np.isin(Gr[c]["plain"], list("TFH")).sum()); vq = int(np.isin(Gr[c]["permit"], list("TFH")).sum()); uq = int((Gr[c]["permit"] == "U").sum())
        cq = int((Gr[c]["permit"] == "C").sum())
        o["greedy"][c] = dict(verdict_plain=[vp, n, wilson(vp, n)], verdict_permit=[vq, n, wilson(vq, n)], U_permit=[uq, n, wilson(uq, n)], C_permit=cq)
    o["yes_share_of_firm_verdicts"] = {}
    for c in CONDS:
        firm = np.isin(S[c], ["T", "F"])
        row = {}
        for lab, mask in (("affirmative", ~neg), ("negated", neg)):
            f = firm[mask]; t = (S[c][mask] == "T") & f
            row[lab] = [int(t.sum()), int(f.sum()), round(float(t.sum() / max(1, f.sum())), 3)]
        o["yes_share_of_firm_verdicts"][c] = row
    rd = R["models"][m]["readings"]
    o["registered"] = {k: dict(point=round(rd[k]["point"], 4), ci90=[round(x, 4) for x in rd[k]["ci90"]], word=rd[k]["word"]) for k in ("P58", "P59", "P60", "P61", "P62", "P63")}
    OUT[m] = o
OUT["n7_posthoc_for_comparison"] = {"source": "claude/a5n7_src/posthoc_a5n7.json (hash d965294dfaffc9a7)",
                                     "pass_U_minus_K_equal_margin": {"qwen3": 0.190, "olmo3_think": 0.107},
                                     "exists_invented_SCAFFOLD_minus_NONE_olmo": 0.057}
OUT["u_star_overlap"] = R.get("overlap")
OUT["hash"] = hashlib.sha256(json.dumps(OUT, sort_keys=True).encode()).hexdigest()[:16]
json.dump(OUT, open("posthoc_a5n8.json", "w"), indent=1)
for m in ("qwen3", "olmo3_think"):
    o = OUT[m]; print("\n==", m)
    print(" exists invented:", o["exists_invented"]); print(" exists real:", o["exists_real"])
    for t in ("AGENT", "SCAFFOLD"):
        print(f"  {t}-NONE invented", o[f"exists_invented|{t}-NONE"], " real", o[f"exists_real|{t}-NONE"])
    for c, g in o["greedy"].items():
        print(f"  greedy {c:16s} verdict plain {g['verdict_plain'][0]}/{g['verdict_plain'][1]}  permit {g['verdict_permit'][0]}  U permit {g['U_permit'][0]}  C permit {g['C_permit']}")
    for c, r in o["yes_share_of_firm_verdicts"].items():
        print(f"  yes-share {c:16s} aff {r['affirmative']}  neg {r['negated']}")
print("hash", OUT["hash"])
