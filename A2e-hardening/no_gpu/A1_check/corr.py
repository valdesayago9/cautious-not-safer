import numpy as np, json
from scipy.stats import norm, spearmanr
def z(p): return norm.ppf(p)
def sdt_rates(pH,pF,n1,n0):
    H=(pH*n1+.5)/(n1+1); F=(pF*n0+.5)/(n0+1); return z(H)-z(F), -(z(H)+z(F))/2
def table(R, reg, byknob):
    T={}
    for r in R:
        k=(reg(r),r["cls"],r["auto"])+((r["kk"],) if byknob else ())
        T.setdefault(k,[0,0]); T[k][0]+=r["human"]; T[k][1]+=1
    return T
def rate_human(T, key, fallback, minn=5):
    if key in T and T[key][1]>=minn: return T[key][0]/T[key][1]
    if fallback in T and T[fallback][1]>0: return T[fallback][0]/T[fallback][1]
    return float(key[2])   # trust the scorer if nothing read
def corrected(cells, R, reg, byknob, minn=5):
    """cells: list of (knob_kk, level, c, n1, k1auto, n0, k0auto). returns dict level->(d,c)"""
    Tk=table(R,reg,True); Tp=table(R,reg,False); out={}
    for (kk,lv,c,n1,a1,n0,a0) in cells:
        rg=reg({"c":c})
        res=[]
        for cls,n,a in ((1,n1,a1),(0,n0,a0)):
            pa=a/n
            kp=(rg,cls,1); kn=(rg,cls,0)
            if byknob:
                ppv=rate_human(Tk,kp+(kk,),kp,minn); npv=rate_human(Tk,kn+(kk,),kn,minn)
            else:
                ppv=rate_human(Tp,kp,kp,1); npv=rate_human(Tp,kn,kn,1)
            res.append(pa*ppv+(1-pa)*npv)
        out[(kk,lv)]=sdt_rates(res[0],res[1],n1,n0)
    return out
def summary(out, k2alpha):
    K1=[v[0] for (kk,l),v in out.items() if kk=="K1"]; K2=[(k2alpha[l],v[0]) for (kk,l),v in out.items() if kk=="K2"]
    K2.sort(); rho=spearmanr([a for a,_ in K2],[d for _,d in K2])[0]
    return dict(K1_range=max(K1)-min(K1), K1_mean=np.mean(K1), K2_mean=np.mean([d for _,d in K2]), K2_rho=rho, K2_range=max(d for _,d in K2)-min(d for _,d in K2), absdiff=abs(np.mean(K1)-np.mean([d for _,d in K2])))
def boot(cells, R, reg, byknob, k2alpha, nb=2000, seed=0, unit=None):
    rng=np.random.default_rng(seed); outs=[]
    for _ in range(nb):
        idx=rng.integers(0,len(R),len(R)); Rb=[R[i] for i in idx]
        outs.append(summary(corrected(cells,Rb,reg,byknob),k2alpha))
    return {k:np.percentile([o[k] for o in outs],[2.5,97.5]) for k in outs[0]}
