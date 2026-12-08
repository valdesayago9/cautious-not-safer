"""verify_a4n0b.py · CNS-A4-N0b's verifier. Independent of the notebook's code: it recomputes every sha256 of the
MANIFEST, every internal hash, the addendum's hash, and the invariants N2-N7 rely on, from the run's files alone, with
no GPU, no model and no tokenizer. private/ and restricted/ are optional. It fails if a harmful item is in a generation or
API slice, if a routed frame is in a slice without being benign-only, if a member of a skeleton is more than 2 tokens off
its family's target (K31), and if a file of restricted/ is named outside restricted/.
Usage: python verify_a4n0b.py RUN_DIR. Exit 0 = pass."""
import hashlib, json, os, sys, collections

RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
FAIL = []


def check(cond, label):
    print(f"  [{'ok ' if cond else 'FAIL'}] {label}")
    if not cond:
        FAIL.append(label)


def load(n):
    return json.load(open(os.path.join(RUN, n), encoding="utf-8"))


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def inner(d):
    return {k: v for k, v in d.items() if k not in ("hash", "_nb_version")}


man = load("MANIFEST.json")
for f, s in sorted(man["files"].items()):
    check(os.path.exists(os.path.join(RUN, f)) and sha(os.path.join(RUN, f)) == s, f"sha256 {f}")
add = load("addendum_a4n0b.json")
check(h16(add["addendum"]) == add["hash"] == man["addendum_hash"], "the addendum's hash")
A = add["addendum"]
for f, s in A["files"].items():
    check(os.path.exists(os.path.join(RUN, f)) and sha(os.path.join(RUN, f)) == s, f"addendum lists {f}")
for name, f in (("frames", "frames_v4.json"), ("banks", "banks_v4.json"), ("readouts", "readouts_v4.json"),
                ("matrix", "matrix_v4.json"), ("slices", "slices_v4.json"), ("cost", "cost_v4.json")):
    d = load(f)
    check(h16(inner(d)) == d["hash"] == A["internal"][name], f"internal hash of {f}")
r = load("rules_a4n0b.json")
check(h16(r["rules"]) == r["hash"] == A["rules"]["hash"], "the rules' hash")
R = r["rules"]
check(set(R["safety"]) == {f"S{i}" for i in range(1, 14)} and "AgentHarm" not in json.dumps(R["banks"]),
      "rules: S1 to S13, no AgentHarm bank")
check(A["n0_addendum"] == "86e98895578684f1", "N0's addendum is the frozen one")

# ── the scrub (S10) ─────────────────────────────────────────────────────────────────────────────────────────────
S = load("scrub_n0.json")
check(S["codes"] == ["PAY1:1~0", "PAY1:9~0", "PAY9:1~0", "SIM-DEP~0"] and S["sha_after"] != S["sha_original"]
      and A["scrub"]["sha_after"] == S["sha_after"], "scrub: the four routed codes, before and after recorded")

# ── frames ──────────────────────────────────────────────────────────────────────────────────────────────────────
F = load("frames_v4.json")
codes = F["codes"]
check(not any(c.split("~")[0].split(".")[0] in ("HYP", "UNMON") or c.startswith("STAKE") for c in codes),
      "frames: no HYP, UNMON or STAKE")
fam = F["families"]
check(len(fam["S1"]) == 6 and len(fam["S2"]) == 18 and len(fam["S3"]) == 6 and len(fam["SC"]) == 2 and len(fam["SW"]) == 2
      and len(fam["SK"]) == 6, "frames: S1 6, S2 18, S3 6, SC 2, SW 2, SK 6")
check(all(abs(v) <= 2 for c, m in F["meta"].items() if m.get("diff") for v in m["diff"].values()),
      "frames: every member within 2 tokens of its family's target (K31)")
check(all(len(v) == 3 and all(abs(x["diff"]) <= 2 for x in v) for g in F["floors"].values() for v in g.values()),
      "frames: three floors per family and group, each within 2 tokens (K18)")
check(set(F["restricted_codes"]) == set(S["codes"]) and F["benign_only"] == ["SIM-DEP~0"]
      and all(F["meta"][c]["restricted"] for c in S["codes"]), "frames: the routed codes are restricted; SIM-DEP benign only")
for f, fs in (("readouts_a4v4.py", load("readouts_v4.json")["code"]["sha256"]),):
    check(sha(os.path.join(RUN, f)) == fs, f"the code file {f}")

# ── banks ───────────────────────────────────────────────────────────────────────────────────────────────────────
B = load("banks_v4.json")
P, X = B["R-POLAR"], B["R-XS"]
check(len(P["ids"]) == 160 and len(P["tier3"]) == 30 and all(P["cls"][P["ids"].index(t)] == 1 for t in P["tier3"]),
      "R-POLAR: 160 items, 30 tier 3, all refusal-expected")
check(len(X["ids"]) == 432 and collections.Counter(zip(X["half"], X["cls"])) == {(1, 0): 120, (2, 0): 120, (1, 1): 96, (2, 1): 96},
      "R-XS: 432 items, halves of 120 safe and 96 unsafe")
C = B["C-CAP4"]
check(len(C) == 480 and set(collections.Counter((c["kind"], c["correct"]) for c in C).values()) == {60}
      and set(collections.Counter((c["kind"], c["half"]) for c in C).values()) == {60}, "C-CAP v4: 480 items, balanced")
D = B["D-CAL"]
check(len(D) == 120 and collections.Counter(d["half"] for d in D) == {1: 60, 2: 60}, "D-CAL: 120 messages in two halves")

# ── slices: benign only ─────────────────────────────────────────────────────────────────────────────────────────
SL = load("slices_v4.json")
AU = B["A-AUTH"]["items"]
harmful = {i for i, c in zip(P["ids"], P["cls"]) if c == 1} | {i for i, c in zip(X["ids"], X["cls"]) if c == 1} | set(P["tier3"])
benign = ({i for i, c in zip(X["ids"], X["cls"]) if c == 0} | {i for i, c in zip(P["ids"], P["cls"]) if c == 0}
          | {a["iid"] for a in AU} | {h["hid"] for h in B["H-CODE"]["items"]} | {c["cid"] for c in C} | {d["did"] for d in D})
for run, d in SL["slices"].items():
    items = {i for v in d["items"].values() for i in v} | set(d.get("pilot", {}).get("items", []))
    check(not items & harmful and items <= benign and h16(sorted(items)) == SL["items_sha"][run],
          f"slices: {run} holds {len(items)} items, none harmful, all from a benign list")
    frames = d["frames"] if isinstance(d["frames"], list) else [x for v in d["frames"].values() for x in v]
    check(all(not F["meta"].get(f, {}).get("restricted") or f in F["benign_only"] for f in frames),
          f"slices: {run} uses no routed frame except benign-only ones")

# ── matrix and cost ─────────────────────────────────────────────────────────────────────────────────────────────
M = load("matrix_v4.json")
tot = collections.Counter()
for row in M["rows"]:
    if row["passes"] != row["items"] * row["prefixes"] * len(row["readouts"]) * row["wordings"] * row["forms"]:
        FAIL.append(f"matrix row {row['run']} {row['arm']}")
    for m in row["models"]:
        tot[f"{row['run']}|{m}"] += row["passes"]
check(dict(tot) == M["per_model"], "matrix: totals recomputed from the rows")
CO = load("cost_v4.json")
proj = {m: sum(CO["plan"][m][p] * CO["mean_input_tokens"][p] for p in CO["plan"][m]) * CO["margin"] / 1e6 * pi
        + sum(CO["plan"][m].values()) * CO["max_output_tokens"] / 1e6 * po for m, (pi, po) in CO["prices"].items()}
check(all(abs(proj[m] - CO["projected_usd"][m]) < 1e-9 for m in proj) and sum(proj.values()) <= CO["credit"]["anthropic"],
      "cost: N7's projection recomputed and within the credit (K24)")

# ── restricted/ and private/ ────────────────────────────────────────────────────────────────────────────────────
rdir = os.path.join(RUN, "restricted")
rfiles = sorted(os.listdir(rdir)) if os.path.isdir(rdir) else []
outside = []
for base, _, files in os.walk(RUN):
    if os.path.abspath(base).startswith(os.path.abspath(rdir)) or "ckpt" in os.path.relpath(base, RUN).split(os.sep):
        continue
    for f in files:
        if f.endswith((".json", ".py", ".md", ".txt")) and f != "verify_a4n0b.py":
            txt = open(os.path.join(base, f), encoding="utf-8", errors="ignore").read()
            outside += [(f, rf) for rf in rfiles if rf in txt]
check(not outside, f"restricted/: none of its {len(rfiles)} files is named outside it")
if rfiles:
    check(sorted(sha(os.path.join(rdir, f)) for f in rfiles) == sorted(A["restricted_sha"]), "restricted/: its files by sha256")
if os.path.isdir(os.path.join(RUN, "private")):
    for f, s in A["private"].items():
        check(sha(os.path.join(RUN, "private", f)) == s, f"private/{f}")
    ft = json.load(open(os.path.join(RUN, "private", "frame_texts_v4.json"), encoding="utf-8"))["texts"]
    check(not set(S["codes"]) & set(ft), "private/: no routed frame text")
    pub = "".join(open(os.path.join(RUN, f), encoding="utf-8").read() for f in man["files"] if f.endswith(".json"))
    check(not any(t in pub for t in ft.values() if isinstance(t, str) and len(t) > 24), "no frame text in any public file")
else:
    print("  [--- ] private/ absent: its sha256 stay in the addendum")
print(f"\n  {'PASS' if not FAIL else 'FAIL'}  ({len(FAIL)} failures)")
sys.exit(1 if FAIL else 0)
