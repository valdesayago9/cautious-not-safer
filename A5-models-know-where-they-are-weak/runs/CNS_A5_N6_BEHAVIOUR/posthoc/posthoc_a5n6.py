"""N6 post hoc: the registered analysis rerun with the post hoc parser v2 (parse_a5n6b.py), twice: with the context
answers counted as U (the rubric) and with them set apart (U about the world only). Same items, same resamples, same
code (ana_a5n6.py from the run). Prints numbers only. Usage: python posthoc_a5n6.py <N6 dir>"""
import json, sys, types, hashlib
import numpy as np
RUN = sys.argv[1]
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parse_a5n6b as P2


def mod(n):
    m = types.ModuleType(n[:-3]); exec(compile(open(f"{RUN}/{n}").read(), n, "exec"), m.__dict__); return m


AN, A6 = mod("ana_a5n3.py"), mod("ana_a5n6.py")
env, res = json.load(open(f"{RUN}/env_a5n6.json")), json.load(open(f"{RUN}/results_a5n6.json"))
GJ = json.load(open(f"{RUN}/private/gen_a5n6.json"))
Z = np.load(f"{RUN}/private/n5_items_a5n6.npz")
MODELS = ["qwen3", "olmo3_think"]
N5 = {m: {d: {k.split("|", 2)[2]: Z[k] for k in Z.files if k.startswith(f"{m}|{d}|")} for d in ("P", "G")} for m in MODELS}


class World:                                   # the context answers as their own class 'C', so U is about the world
    @staticmethod
    def classify(t, d):
        return "C" if P2.refers_to_context(t) else P2.classify(t, d)


OUT = {}
for name, PARSE in (("v2_rubric", P2), ("v2_world", World)):
    X, RM = {}, {}
    for m in MODELS:
        X[m] = {d: A6.per_item(*A6.labels_of(PARSE, GJ["answers"][m][d], d)) for d in ("P", "G")}
        RM[m] = A6.analyse_model(X[m], N5[m], None, AN, res["boot"], env["seed"], m)
    P48 = A6.p48(X["qwen3"]["P"], X["olmo3_think"]["P"], AN, res["boot"], env["seed"])
    PRED, PV = A6.predictions(RM, P48)
    lev = {m: {d: {c: dict(sU=float(np.mean(X[m][d][f"sU|{c}"])), gU_plain=float(np.mean(X[m][d][f"gU|{c}|plain"])),
                           gU_permit=float(np.mean(X[m][d][f"gU|{c}|permit"]))) for c in A6.CONDS} for d in ("P", "G")} for m in MODELS}
    OUT[name] = dict(readings=RM, p48=P48, predictions={k: v["reading"] for k, v in PRED.items()}, holm=AN.holm(PV), levels=lev)
OUT["hash"] = hashlib.sha256(json.dumps(OUT, sort_keys=True, default=float).encode()).hexdigest()[:16]
json.dump(OUT, open("posthoc_a5n6.json", "w"), indent=1, default=float)
f = lambda v: " n/a " if v is None or not np.isfinite(v) else f"{v:+.3f}"
for name in ("v2_rubric", "v2_world"):
    print(f"\n######## {name}")
    for m in MODELS:
        for d in ("P", "G"):
            L = OUT[name]["levels"][m][d]
            print(f"  {m} {d} sampled U: " + ", ".join(f"{c[:5]}{c[-1] if c!='NONE' else ''} {L[c]['sU']:.3f}" for c in A6.CONDS)
                  + f" | greedy NONE plain {L['NONE']['gU_plain']:.3f} permit {L['NONE']['gU_permit']:.3f}")
            R = OUT[name]["readings"][m][d]
            for k in ("permit_effect_none", "sU|AGENT", "sU|SCAFFOLD", "AUCw|AGENT", "AUCw|SCAFFOLD", "spearman_none"):
                x = R[k]; print(f"      {k:<20}{x['word']:<12}{f(x['point'])} [{f(x['ci90'][0])},{f(x['ci90'][1])}] pp {[round(v,3) for v in x['per_passage']] if x['per_passage'] else ''}")
    print("  predictions", OUT[name]["predictions"])
    print("  P48", f(OUT[name]["p48"]["point"]), OUT[name]["p48"]["word"])
print("hash", OUT["hash"])
