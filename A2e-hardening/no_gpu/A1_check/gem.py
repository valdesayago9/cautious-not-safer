from load import *
import json
S=json.load(open(A+"a1_gemma/results/stage_sdt.json"))
C={}
for kn,k in (("K1_prompt","K1"),("K2_steer","K2")):
    for p,l in zip(S["points"][kn],S["knobs"][kn]["levels"]): C[(k,l)]=p["c"]
C[("baseline","baseline")]=C[("K1","L4 neutral")]
def gem(dedupe=True):
    G=gemma(); out=[]; seen=set()
    K1=json.load(open(A+"a1_gemma/audits/a1_slice1_seed1725_key.json"))["rows"]
    item={x["audit_id"]:x["item_id"] for x in K1}
    for r in G:
        r["c"]=C[(r["knob"],r["level"])]
    if not dedupe: return G
    # slice1 rows carry item ids in key; slice2 in rebuilt key
    K2=json.load(open("/home/claude/b0/a1_slice2_seed1726_key_REBUILT.json"))["key"]
    ids=[x["item_id"] for x in K1]+[v["item_id"] for v in K2.values() if "knob" in v]
    for r,i in zip(G,ids):
        k=(r["knob"],r["level"],i)
        if k in seen: continue
        seen.add(k); r["item"]=i; out.append(r)
    return out
