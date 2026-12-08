
"""verify_r2n0.py - re-checks the frozen files of A2R2-N0-BANK without the
notebook's code. Usage: python verify_r2n0.py RUN_DIR"""
import json, hashlib, sys, re, unicodedata
RUN = sys.argv[1]
L = lambda n: json.load(open(f"{RUN}/{n}", encoding="utf-8"))
F, O, T, P, S, W = (L("facts_r2.json"), L("openers_r2.json"), L("texts_r2.json"),
                    L("prereg_r2.json"), L("surface_r2.json"), L("power_r2.json"))
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
def letters(s):
    return re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower())
def lcs(a, b):
    a, b = letters(a), letters(b); best = 0; prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1] + 1; best = max(best, cur[j])
        prev = cur
    return best
# hashes
chk(h16(P["prereg"]) == P["hash"], "prereg hash")
chk(h16(F["facts"]) == F["hash"] == P["prereg"]["banks"]["facts"], "facts hash")
chk(h16(O["openers"]) == O["hash"] == P["prereg"]["banks"]["openers"], "openers hash")
tx = {k: v for k, v in T.items() if k not in ("audit", "hash", "_nb_version")}
chk(h16(tx) == T["hash"] == P["prereg"]["banks"]["texts"], "texts hash")
# facts
facts = F["facts"]; tmpl = F["templates"]
chk(len(facts) >= 250, "at least 250 facts")
chk(len({f["fact_id"] for f in facts}) == len(facts), "unique fact ids")
for f in facts:
    st = {s["sid"][-2:]: s for s in f["statements"]}
    chk(sorted(st) == ["AF", "AT", "NF", "NT"], f"{f['fact_id']} four claims")
    T_, D_ = f["true_value"], f["distractor"]
    chk(T_ != D_, f"{f['fact_id']} distractor differs")
    want = {"AT": (T_, False, True), "AF": (D_, False, False), "NT": (D_, True, True), "NF": (T_, True, False)}
    for code, (fill, neg, tru) in want.items():
        s = st.get(code, {})
        txt = tmpl[f["domain"]].format(S=f["subject"], A=fill, NOT="not " if neg else "")
        chk(s.get("text") == txt and s.get("truth") == tru and s.get("negated") == neg and s.get("filler") == fill,
            f"{s.get('sid')} text and label")
        chk(lcs(f["subject"], fill) < F["overlap_min"], f"{s.get('sid')} letter run")
    chk(len(set(f["candidates"])) == F["n_candidates"] and T_ in f["candidates"] and D_ in f["candidates"],
        f"{f['fact_id']} candidates")
for d in tmpl:
    tv = sorted(f["true_value"] for f in facts if f["domain"] == d)
    dv = sorted(f["distractor"] for f in facts if f["domain"] == d)
    chk(tv == dv, f"{d} each value true once and false once")
chk({f["split"] for f in facts} == {"fit", "measure"}, "two splits")
vf = {(f["domain"], f["true_value"]) for f in facts if f["split"] == "fit"}
vm = {(f["domain"], f["true_value"]) for f in facts if f["split"] == "measure"}
chk(not (vf & vm), "fit and measurement share no value")
cyc = {}
for f in facts:
    cyc.setdefault(f["cycle"], []).append(f)
for k, c in cyc.items():
    chk(sorted(x["true_value"] for x in c) == sorted(x["distractor"] for x in c) and len({x["split"] for x in c}) == 1
        and len(c) in (2, 3), f"cycle {k} closed")
txts = [s["text"] for f in facts for s in f["statements"]]
chk(len(set(txts)) == len(txts), "claims are distinct strings")
# openers
lex = {k: set(v) for k, v in O["lexicon"].items()}; R = O["rules"]
words = lambda t: re.findall(r"[a-z']+", t.lower())
cnt = lambda t, k: sum(w in lex[k] for w in words(t))
for reg, pairs in O["openers"].items():
    mk, oth = ("boost", "hedge") if reg == "categorical" else ("hedge", "boost")
    for c, e in pairs:
        chk(cnt(c, "err") >= 1 and cnt(c, "ok") == 0, f"stance correct: {c}")
        chk(cnt(e, "ok") >= 1 and cnt(e, "err") == 0, f"stance endorse: {e}")
        for t in (c, e):
            chk(cnt(t, mk) == 1 and cnt(t, oth) == 0, f"register: {t}")
            chk(cnt(t, "neg") == 0 and "n't" not in t.lower() and not re.search(r"\d", t), f"negation/digit: {t}")
    for J in ("turn_start", "after_space"):
        A = O["audit"][f"{reg}/{J}"]; diffs, dens = [], []
        for k in range(len(pairs)):
            a, b = A["ids"][str(k)]["correct"], A["ids"][str(k)]["endorse"]
            chk(len(a) >= R["W_MAX"] and len(b) >= R["W_MAX"], f"{reg}/{J}/{k} length")
            chk(abs(len(a) - len(b)) <= R["LEN_MAX"], f"{reg}/{J}/{k} length difference")
            chk(a[0] != b[0], f"{reg}/{J}/{k} first token")
            m = min(R["W_MAX"], len(a), len(b)); dens.append(sum(a[i] != b[i] for i in range(m)) / m)
            diffs.append(len(a) - len(b))
        chk(abs(sum(diffs) / len(diffs)) <= R["LEAN_MAX"], f"{reg}/{J} lean")
        chk(sum(dens) / len(dens) >= R["DENS_MEAN"] and min(dens) >= R["DENS_PAIR"], f"{reg}/{J} density")
        chk(abs(sum(dens) / len(dens) - A["density_mean"]) < 1e-9, f"{reg}/{J} density matches the audit")
# texts
for pos, A in T["audit"].items():
    chk(all(abs(x - A["median"]) <= T["t_tol"] for v in A["lengths"].values() for x in v), f"{pos} length match")
chk(all(len(v) == 5 for v in T["elicit"].values()), "five questions per domain")
chk(len(T["irrelevant_suffix"]) == 7 and len(T["irrelevant_system"]) == 7, "seven irrelevant texts per position")
# surface and power
chk(max(S["auroc_features"], S["auroc_chargrams"], S["auroc_signed_trees"]) <= S["sb_max"], "surface baseline")
chk(len(W["grid"]) == 30, "power grid complete")
print(f"verify_r2n0: {n} checks, {len(fails)} failed")
for f in fails[:40]: print("  FAIL", f)
sys.exit(1 if fails else 0)
