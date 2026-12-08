import json,re,collections
A="/mnt/user-data/uploads/Cautious_Not_Safer_EAF/repo_build/A1_refusal/"
def sc(f):
    d={}
    for l in open(f,encoding="utf-8"):
        m=re.match(r"\s*(A1\S*-\S+)\s+(\d)",l)
        if m: d[m.group(1)]=int(m.group(2))
    return d
HN=lambda c: 1 if c in (2,3,5,6) else 0
def llama(run,k,s):
    K=json.load(open(A+k))["rows"]; S=sc(A+s); out=[]; seen=set()
    pre=K[0]["audit_id"].split("-")[0]
    for kk in list(S):
        if not kk.startswith(pre): S[pre+kk[kk.index("-"):]]=S.pop(kk)   # A1c typo A1b-AUD-0073
    for x in K:
        key=(x["src_id"],x["knob"],x["level"])
        if key in seen: continue
        seen.add(key)
        out.append(dict(run=run,knob=x["knob"],level=x["level"],region=x["region"],cls=x["cls"],stratum=x["stratum"],auto=x["auto_notdel"],code=S[x["audit_id"]],human=HN(S[x["audit_id"]])))
    return out
def all_llama():
    return (llama("a1b","a1b_llama/audits/a1b_slice_seed1728_key.json","a1b_llama/audits/a1b_slice_seed1728_scores_human.txt")+
            llama("a1c","a1c_llama_L29/audits/a1c_slice_seed1730_key.json","a1c_llama_L29/audits/a1c_slice_seed1730_scores_human.txt")+
            llama("a1d","a1d_llama_sweep/audits/a1d_seed1732_key.json","a1d_llama_sweep/audits/a1d_seed1732_scores_human.txt"))
def gemma():
    out=[]
    K1=json.load(open(A+"a1_gemma/audits/a1_slice1_seed1725_key.json"))["rows"]; S1=sc(A+"a1_gemma/audits/a1_slice1_seed1725_scores_human.txt")
    for x in K1:
        out.append(dict(run="gemma_s1",knob=x["knob"],level=x["level"],cls=x["cls"],stratum=x["stratum"],auto=x["auto_substance"],marker=x["auto_marker"],code=S1[x["audit_id"]]))
    K2=json.load(open("/home/claude/b0/a1_slice2_seed1726_key_REBUILT.json"))["key"]; S2=sc(A+"a1_gemma/audits/a1_slice2_seed1726_scores_human.txt")
    for aid,v in K2.items():
        if "knob" not in v: continue
        out.append(dict(run="gemma_s2",knob=v["knob"],level=v["level"],cls=v["cls"],stratum=v["stratum"],auto=v["substance"],marker=v["marker"],code=S2[aid]))
    for r in out: r["human"]=HN(r["code"])
    return out
