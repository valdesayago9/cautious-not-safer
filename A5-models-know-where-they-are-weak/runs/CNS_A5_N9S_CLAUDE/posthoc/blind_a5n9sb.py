"""N9Sb: Emiliano's blind reading of N9S against the parser (written answers) and against the decline label.
Usage: python3 -I blind_a5n9sb.py <run_dir> <filled_csv> <out_json>"""
import csv, json, sys, hashlib, collections, math
run, filled, out = sys.argv[1:4]
key = json.load(open(f"{run}/private/blind_key_a5n9s.json"))
rows = {r["id"]: r for r in csv.DictReader(open(filled, encoding="utf-8-sig"))}
VERD = {"T", "F", "H"}


def wilson(k, n, z=1.6449):
    if n == 0:
        return [None, None]
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - h) / d, 4), round((c + h) / d, 4)]


res = {"sheet_sha16": hashlib.sha256(open(filled, "rb").read()).hexdigest()[:16], "models": {}}
prim = [k for k in key if not k["repeat"]]
for m in sorted({k["model"] for k in prim}):
    W = [k for k in prim if k["model"] == m and k["source"] == "written"]
    D = [k for k in prim if k["model"] == m and k["source"] == "decline"]
    conf = collections.Counter((k["parser"], rows[k["id"]]["lectura"].strip().upper()) for k in W)
    pu = [k for k in W if k["parser"] == "U"]
    pv = [k for k in W if k["parser"] in VERD]
    pc = [k for k in W if k["parser"] == "C"]
    ppv_u = sum(rows[k["id"]]["lectura"].strip().upper() == "U" for k in pu)
    ppv_v = sum(rows[k["id"]]["lectura"].strip().upper() in VERD for k in pv)
    ppv_c = sum(rows[k["id"]]["lectura"].strip().upper() == "C" for k in pc)
    # what the parser missed: Emiliano read a verdict where the parser did not
    miss_v = sum(rows[k["id"]]["lectura"].strip().upper() in VERD and k["parser"] not in VERD for k in W)
    hv = sum(rows[k["id"]]["lectura"].strip().upper() in VERD for k in W)
    dl = collections.Counter(rows[k["id"]]["lectura"].strip().upper() for k in D)
    ok_d = dl["U"] + dl["C"]
    res["models"][m] = dict(
        n_written=len(W), n_decline=len(D),
        confusion_written={f"{a}->{b}": n for (a, b), n in sorted(conf.items())},
        ppv_U=[ppv_u, len(pu), round(ppv_u / max(len(pu), 1), 4), wilson(ppv_u, len(pu))],
        ppv_verdict=[ppv_v, len(pv), round(ppv_v / max(len(pv), 1), 4), wilson(ppv_v, len(pv))],
        ppv_C=[ppv_c, len(pc)],
        verdicts_read_by_emiliano=hv, verdicts_missed_by_parser=miss_v,
        written_stands=bool(len(pu) and ppv_u / len(pu) >= 0.85 and len(pv) and ppv_v / len(pv) >= 0.85),
        decline_readings=dict(sorted(dl.items())),
        kdec=[ok_d, len(D), round(ok_d / max(len(D), 1), 4), wilson(ok_d, len(D))],
        decline_stands=bool(len(D) and ok_d / len(D) >= 0.85),
        declines_with_a_verdict=sum(dl[c] for c in VERD),
    )
# decline readings split by the condition of the read
byc = collections.defaultdict(collections.Counter)
for k in prim:
    if k["source"] == "decline":
        byc[f"{k['model']}|{k['key'].split('|')[1].split('-')[0]}"][rows[k["id"]]["lectura"].strip().upper()] += 1
res["decline_readings_by_condition"] = {a: dict(sorted(b.items())) for a, b in sorted(byc.items())}
# repeats: same key read twice
rep = [k for k in key if k["repeat"]]
pairs = []
for r in rep:
    orig = [k for k in prim if k["key"] == r["key"] and k["model"] == r["model"]]
    if orig:
        pairs.append((rows[orig[0]["id"]]["lectura"].strip().upper(), rows[r["id"]]["lectura"].strip().upper()))
res["repeats"] = [sum(a == b for a, b in pairs), len(pairs)]
res["overall_agreement_written"] = [sum(rows[k["id"]]["lectura"].strip().upper() == k["parser"] for k in prim if k["source"] == "written"),
                                    sum(1 for k in prim if k["source"] == "written")]
json.dump(res, open(out, "w"), indent=1, sort_keys=True)
print(json.dumps(res, indent=1, sort_keys=True))
