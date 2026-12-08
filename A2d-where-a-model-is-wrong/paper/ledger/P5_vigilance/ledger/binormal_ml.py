"""Post hoc: binormal maximum-likelihood (ordinal, 12 categories) zROC slopes on Llama's frontier, beside the sd ratio and the empirical z-slope."""
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get("R3_RUNS", os.path.join(_HERE, "..", "..", "..", "..", "runs"))
_LED = _HERE
import json, math, numpy as np
from scipy.stats import norm, skew
from scipy.optimize import minimize
R3=RUNS; C6=f"{R3}/A2R3_N6C_LLAMA"
AN={}; exec(open(f"{C6}/analysis_r3n6c.py").read(), AN)
meta=json.load(open(f"{C6}/meta_r3n6c.json")); meta.pop("_nb_version",None)
D=AN["unpack"](np.load(f"{C6}/arrays_r3n6c.npz"), meta); C=D["conds"]; P=D["pairs"]; kS=D["meta"]["keep"]["S"]
def zcurve(s,n,fq=np.linspace(.03,.97,33)):
    th=np.quantile(n,1-fq)  # thresholds so that F = fq
    F=np.array([(n>t).mean() for t in th]); H=np.array([(s>t).mean() for t in th])
    ok=(H>.005)&(H<.995)
    return norm.ppf(F[ok]),norm.ppf(H[ok])
def binormal_ml(s,n,k=12):
    # ordinal binormal ML (Dorfman-Alf) with k thresholds at pooled quantiles
    th=np.quantile(np.concatenate([s,n]),np.linspace(0,1,k+2)[1:-1])
    cs=np.histogram(s,np.r_[-np.inf,th,np.inf])[0]; cn=np.histogram(n,np.r_[-np.inf,th,np.inf])[0]
    def nll(p):
        a,lb=p[0],p[1]; b=math.exp(lb); z=np.sort(p[2:])
        # noise ~ N(0,1), signal ~ N(a, 1/b); cumulative probs at z
        Fn=norm.cdf(np.r_[-np.inf,z,np.inf]); Fs=norm.cdf((np.r_[-np.inf,z,np.inf]-a)*b)
        pn=np.diff(Fn).clip(1e-12); ps=np.diff(Fs).clip(1e-12)
        return -(cn*np.log(pn)).sum()-(cs*np.log(ps)).sum()
    z0=norm.ppf(np.cumsum(cn)[:-1]/cn.sum()).clip(-4,4)
    r=minimize(nll,np.r_[1.0,0.0,z0],method="Nelder-Mead",options=dict(maxiter=40000,maxfev=40000,xatol=1e-6,fatol=1e-8))
    r=minimize(nll,r.x,method="BFGS")
    return math.exp(r.x[1])   # zROC slope = sd_noise/sd_signal = b
OUT={}
for key in ["PB-OWN/0","PB-OWN/1","PB-OWN/2","PB-PERSON/0","EP/0","EP/1","EP/2"]:
    p="frontier"; idx=P[p]["idx"]; sg=P[p]["sig"].astype(bool)
    for name,x in (("stage1",-C[key][p]),("report",AN["pairs_dv"](C[key]["lpS"],kS).mean(1)[idx])):
        s,n=x[sg],x[~sg]; zf,zh=zcurve(s,n); b=np.polyfit(zf,zh,1)[0]
        OUT[f"{key}|{name}"]=dict(sd_ratio=float(n.std(ddof=1)/s.std(ddof=1)), zslope_F=float(b), binormal_ml=float(binormal_ml(s,n)))
        print(f"{key:12s} {name:6s} sd-ratio {n.std(ddof=1)/s.std(ddof=1):.2f}  empirical z-slope (F 3-97%) {b:.2f}  binormal-ML slope {binormal_ml(s,n):.2f}")

json.dump(OUT, open(os.path.join(_LED, "binormal_ml.json"),"w"), indent=1)
