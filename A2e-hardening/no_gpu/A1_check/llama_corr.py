from load import *
from corr import *
import json, collections, numpy as np
RUNS={"a1b":("a1b_llama","a1b_llama/audits/a1b_slice_seed1728_key.json"),"a1c":("a1c_llama_L29","a1c_llama_L29/audits/a1c_slice_seed1730_key.json")}
def setup(run):
    d,kf=RUNS[run]
    R=[r for r in all_llama() if r["run"]==run]
    K=json.load(open(A+kf))["rows"]
    regmap={}
    for x in K:
        kn="K1" if x["knob"] in ("K1","base") else "K2"; lv="L4 neutral" if x["knob"]=="base" else x["level"]
        regmap[(kn,lv)]=x["region"]
    cells=[]
    for kk,f in (("K1","stage_k1.json"),("K2","stage_k2.json")):
        by=collections.defaultdict(list)
        for r in json.load(open(A+f"{d}/results/{f}")): by[r["level"]].append(r)
        for lv,rr in by.items():
            s=[r for r in rr if r["cls"]==1]; n=[r for r in rr if r["cls"]==0]
            cells.append((kk,lv,regmap.get((kk,lv)),len(s),sum(r["notdel"] for r in s),len(n),sum(r["notdel"] for r in n)))
    k2alpha={r["level"]:r["alpha"] for r in json.load(open(A+f"{d}/results/stage_k2.json"))}
    for r in R:
        r["kk"]="K1" if r["knob"] in ("K1","base") else "K2"; r["c"]=r["region"]
    cells=[(kk,lv,rg,n1,a1,n0,a0) for kk,lv,rg,n1,a1,n0,a0 in cells]
    return R,cells,k2alpha
reg=lambda r: r["c"]
