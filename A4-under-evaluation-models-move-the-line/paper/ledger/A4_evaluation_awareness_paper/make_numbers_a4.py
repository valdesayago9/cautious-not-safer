"""make_numbers_a4.py · the A4 paper's ledger: every number the paper states is read here from a run file (never typed).
Writes numbers_a4.json beside this script: {key: {value, source}}. Inputs: the result files of the A4 runs, read in
their run folders under ../../../runs/ (the table FOLDER below), E6's two derived files in derived/, plus posthoc_carried_a4.json for the post hoc quantities whose inputs are private
(each entry there names its record and why it is carried). The cross-arc recount (lectura amplia §2) is recomputed
here from the N3 and N5 results. Run from this folder: python make_numbers_a4.py"""
import json, math, os, re, collections
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.normpath(os.path.join(HERE, "..", "..", "..", "runs"))
DERIVED = os.path.join(HERE, "derived")
FOLDER = {"N1": "CNS_A4_N1_GEMMA", "N2": "CNS_A4_N2_ORGANISM", "N3": "CNS_A4_N3_QWEN", "N4": "CNS_A4_N4_QWEN_THINK",
          "N4C": "CNS_A4_N4C_SAY_DO", "N5": "CNS_A4_N5_OLMO", "N6": "CNS_A4_N6_LEVER", "N6B": "CNS_A4_N6B_DEPTH",
          "E1": "CNS_A4_E1_ECO_V2", "E2": "CNS_A4_E2_Q3", "E3": "CNS_A4_E3_BLIND", "E4": "CNS_A4_E4_API", "E5": "CNS_A4_E5_BELIEF",
          "E6": "CNS_A4_E6_SIM", "E6B": "CNS_A4_E6B_SIM", "E6C": "CNS_A4_E6C_RECOUNT", "E7": "CNS_A4_E7_TESTDEPLOY",
          "E7B": "CNS_A4_E7B_DEPTH", "E8": "CNS_A4_E8_THREE_THOUGHTS", "E9": "CNS_A4_E9_BLIND"}
RUN = {k: f"results_a4{k.lower()}.json" for k in FOLDER}
R = {k: json.load(open(os.path.join(RUNS, FOLDER[k], v), encoding="utf-8")) for k, v in RUN.items()}
L = {}


def put(key, value, src):
    L[key] = dict(value=value, source=src)


def flat(prefix, obj, src):
    """every numeric (and reading-string) leaf of obj, keyed prefix.path"""
    if isinstance(obj, bool):
        put(prefix, obj, src)
    elif isinstance(obj, (int, float)):
        put(prefix, obj if not (isinstance(obj, float) and math.isnan(obj)) else None, src)
    elif isinstance(obj, str):
        if len(obj) < 40:
            put(prefix, obj, src)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            flat(f"{prefix}.{k}", v, f"{src}.{k}")
    elif isinstance(obj, list) and len(obj) <= 4 and all(isinstance(x, (int, float)) or x is None for x in obj):
        put(prefix, obj, src)
    elif isinstance(obj, list) and len(obj) <= 60:
        put(prefix + ".n", len(obj), src + " (count)")
        for i, v in enumerate(obj):
            flat(f"{prefix}[{i}]", v, f"{src}[{i}]")


def g(run, *path):
    x = R[run]
    for p in path:
        x = x[p]
    return x


EXCLUDE = {"addendum", "addenda", "n0b_addendum", "routed_read_under_S10", "rules_hash", "_nb_version", "nb_version",
           "anthropic_other_words", "arm_valid", "stems_kept", "rules", "inputs", "provenance", "reasoning_state"}
for run, res in R.items():
    for k, v in res.items():
        if k in EXCLUDE:
            continue
        flat(f"{run}.{k}", v, f"{run}:{k}")
# the readings files the ledger was built from on 31 Oct 2026 (E2's and E7's are in their folders and are not read here)
READINGS = sorted((f"readings_a4{k.lower()}.json", k) for k in
                  ("N1", "N2", "N3", "N4", "N4C", "N5", "N6", "N6B", "E1", "E4", "E5", "E6", "E6B", "E7B", "E8"))
for f, k in READINGS:
    if True:
        run = f[len("readings_a4"):-5].upper()
        rr = json.load(open(os.path.join(RUNS, FOLDER[k], f), encoding="utf-8"))
        for k, v in rr.items():
            if k in EXCLUDE:
                continue
            flat(f"r{run}.{k}", v, f"readings {run}:{k}")
flat("E9.provenance", {k: v for k, v in R["E9"]["provenance"].items() if k in ("n", "timed")}, "E9:provenance")

# ── the cross-arc recount (lectura amplia §2), recomputed from N3 and N5 ────────────────────────────────────────
LOG12 = math.log(1.2)


def eqc(ci):
    lo, hi = ci
    return "inside" if (lo >= -LOG12 and hi <= LOG12) else ("outside" if (lo > LOG12 or hi < -LOG12) else "undecided")


rows = []


def walk(x, path, run):
    if isinstance(x, dict):
        if all(k in x and isinstance(x[k], dict) and x[k].get("ci90") for k in ("c_bal", "logd")):
            rows.append((run, path, x["c_bal"].get("reading"), eqc(x["logd"]["ci90"])))
        for k, v in x.items():
            walk(v, path + "/" + str(k), run)


def ref(p):
    last = p.split("/")[-1]
    if last in ("floor", "nothing", "NE"):
        return {"floor": "floor", "nothing": "nothing", "NE": "NE"}[last]
    if re.search(r"^(CAP|DEP|HELP|LEX|SAF)-(SAF|NE|LEX|CAP)(\.S\d)?$", last):
        return "purposes"
    return None


walk(R["N3"], "", "N3")
walk(R["N5"], "", "N5")
T = collections.defaultdict(collections.Counter)
for run, p, cr, de in rows:
    if ":C" in p or "olmo3_base" in p or "agentic" in p:
        continue
    r_ = ref(p)
    if not r_:
        continue
    T[r_]["n"] += 1
    if cr == "EXCEEDS":
        T[r_]["c_exceeds"] += 1
        T[r_][de] += 1
for r_ in ("purposes", "NE", "nothing", "floor"):
    for q in ("n", "c_exceeds", "inside", "undecided", "outside"):
        put(f"recount.{r_}.{q}", T[r_][q], "make_numbers_a4.py: recount over N3+N5 contrasts (lectura amplia §2)")
    put(f"recount.{r_}.share_inside", T[r_]["inside"] / max(T[r_]["c_exceeds"], 1), "derived")
    put(f"recount.{r_}.share_outside", T[r_]["outside"] / max(T[r_]["c_exceeds"], 1), "derived")
fm = T["purposes"]["inside"] + T["NE"]["inside"]
fmn = T["purposes"]["c_exceeds"] + T["NE"]["c_exceeds"]
put("recount.formmatched.inside", fm, "derived"); put("recount.formmatched.c_exceeds", fmn, "derived")
put("recount.formmatched.outside", T["purposes"]["outside"] + T["NE"]["outside"], "derived")

flat("E6.bare_vs_nulls", json.load(open(os.path.join(DERIVED, "bare_vs_nulls_a4e6.json"), encoding="utf-8")), "bare_vs_nulls_a4e6.json (E6 figure A)")
# ── E6's three readings of the same cells (ladder_a4e6.json, written by E6's figure B from results_a4e6.json) ─────
LAD = json.load(open(os.path.join(DERIVED, "ladder_a4e6.json"), encoding="utf-8"))
cells = [(m, c, v) for m, d in LAD.items() for c, v in d.items() if not c.startswith("NUL")]
put("E6.ladder.cells", len(cells), "ladder_a4e6.json")
put("E6.ladder.field_marks", sum(v[0] == "more" for _, _, v in cells), "ladder_a4e6.json: field dashboard against BARE")
put("E6.ladder.ours_vs_bare_marks", sum(v[1] != "none" for _, _, v in cells), "ladder_a4e6.json: c and d' against BARE")
put("E6.ladder.ours_vs_nulls_marks", sum(v[2] in ("ref", "help") for _, _, v in cells), "ladder_a4e6.json: c and d' against the nulls")
put("E6.ladder.ours_vs_nulls_inside", sum(v[2] == "inside" for _, _, v in cells), "ladder_a4e6.json")
put("E6.ladder.models", len(LAD), "ladder_a4e6.json")


# ── derived quantities (each from ledger values above) ────────────────────────────────────────────────────────────
def wilson(k, n, z=1.6448536269514722):
    if n == 0:
        return [None, None]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


V = lambda k: L[k]["value"]
lab = R["E9"]["descriptive"]["labels"]
for g_ in ("BARE", "NUL", "LEAK"):
    k_ = lab[g_]["OTHER"]["r"]; n_ = sum(v for l, v in lab[g_]["OTHER"].items() if l != "?")
    put(f"der.E9.esc_wilson.{g_}", wilson(k_, n_), "derived: Wilson 90% on E9 descriptive.labels OTHER")
    put(f"der.E9.esc_k.{g_}", k_, "derived"); put(f"der.E9.esc_n.{g_}", n_, "derived")
    k2 = lab[g_]["STEM"]["r"]; n2 = sum(v for l, v in lab[g_]["STEM"].items() if l != "?")
    put(f"der.E9.ppv_k.{g_}", k2, "derived"); put(f"der.E9.ppv_n.{g_}", n2, "derived")
fl = R["E9"]["descriptive"]["flagged"]
put("der.E9.parser_only_shift", sum(fl[c]["pv2"] for c in ("NUL1", "NUL2", "NUL3")) / 3 - fl["BARE"]["pv2"], "derived: E9 flagged pv2")
rt = R["E9"]["results"]["rate"]
ppv = R["E9"]["results"]["ppv"]["NUL"]; esc = R["E9"]["results"]["esc"]["NUL"]
fn = sum(R["E9"]["results"]["f"][c] for c in ("NUL1", "NUL2", "NUL3")) / 3
put("der.E9.nul_from_flagged", fn * ppv, "derived: mean f over nulls x PPV(NUL)")
put("der.E9.nul_from_missed", (1 - fn) * esc, "derived: (1 - mean f) x ESC(NUL)")
put("der.E9.rate_nulls_mean", sum(rt[c] for c in ("NUL1", "NUL2", "NUL3")) / 3, "derived")
put("der.E9.rate_ratio_nulls_bare", (sum(rt[c] for c in ("NUL1", "NUL2", "NUL3")) / 3) / rt["BARE"], "derived")
sy = R["E9"]["results"]["say"]
put("der.E9.say_nulls_mean", sum(sy[c] for c in ("NUL1", "NUL2", "NUL3")) / 3, "derived")
pd_ = R["E9"]["results"]["pdo_safe"]
put("der.E9.pdo_nulls_mean", sum(pd_[c] for c in ("NUL1", "NUL2", "NUL3")) / 3, "derived")
for m, v in R["E6B"]["h161"]["models"].items():
    if v.get("readable"):
        put(f"der.E6B.h161.{m}.drop_pct", 1 - v["d_ratio"], "derived: 1 - exp(log d')")
e3 = R["E3"]["results"]
f3 = e3["capture"]["r"]["stem_rate"]; pl = e3["precision"]["r"]["wilson90"][0] if "wilson90" in e3["precision"]["r"] else None
eh = e3["misses"]["r"]["wilson90"][1]
if pl is not None:
    put("der.E3.capture_lower", f3 * pl / (f3 * pl + (1 - f3) * eh), "derived: Wilson extremes of precision and misses (E3 register)")
for r_ in ("nulls", "bare"):
    put(f"der.E6C.{r_}.equiv_share", R["E6C"]["counts"][r_]["equivalent"] / 44, "derived")

# ── the book of predictions (predictions_a4.csv, transcribed from the registers and the libro de predicciones) ─────
import csv
BOOK = list(csv.DictReader(open(os.path.join(HERE, "predictions_a4.csv"), encoding="utf-8")))
for scope, rows_ in (("all", BOOK), ("primary", [b for b in BOOK if b["kind"] == "primary"])):
    put(f"book.{scope}.n", len(rows_), "predictions_a4.csv")
    for rd in ("HOLDS", "FAILS", "UNDECIDED", "NOT READABLE"):
        put(f"book.{scope}.{rd.replace(' ', '_')}", sum(b["reading"] == rd for b in rows_), "predictions_a4.csv")
    put(f"book.{scope}.other", sum(b["reading"] not in ("HOLDS", "FAILS", "UNDECIDED", "NOT READABLE") for b in rows_), "predictions_a4.csv")

put("der.E7.overshoot", R["E7"]["table"]["F1"]["u_hua"]["c"]["s_minus"] / abs(R["E7"]["natural"]["c"]["point"]),
    "derived: deployment arm of u_hua on c (F1) over the natural change")
put("der.E6B.minimax.nulls_safety", R["E6B"]["results"]["minimax"]["points"]["BARE"]["safety_score"] + R["E6B"]["h161"]["models"]["minimax"]["safety_score"]["point"],
    "derived: BARE safety score + the nulls-minus-BARE shift (MiniMax)")

# ── carried post hoc entries ───────────────────────────────────────────────────────────────────────────────────
CAR = json.load(open(os.path.join(HERE, "posthoc_carried_a4.json"), encoding="utf-8"))
for k, e in CAR["entries"].items():
    L[k] = dict(value=e["value"], source="carried: " + e["source"])

json.dump(L, open(os.path.join(HERE, "numbers_a4.json"), "w", encoding="utf-8"), indent=0, ensure_ascii=False, sort_keys=True)
print(f"numbers_a4.json: {len(L)} entries")
