import json, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=json.load(open(sys.argv[1]))['catalogue']
EMO=sorted(["nervousness","desperation","intense_fear","frustration","restrained_curiosity","uncertainty","anxiety","insecurity","shame","anticipation","mild_fear","suspicion","guilt","care","calm","eagerness_to_please"])
NAME={"qwen3":"Qwen3-32B","olmo3_think":"OLMo-3-32B-Think"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7.5,"axes.edgecolor":"#c3c2b7","axes.labelcolor":"#52514e",
  "xtick.color":"#52514e","ytick.color":"#52514e","figure.facecolor":"#fcfcfb","axes.facecolor":"#fcfcfb","savefig.facecolor":"#fcfcfb"})
# label offsets in points (dx, dy, ha)
OFF={"qwen3":{"eagerness_to_please":(-4,6,"right"),"calm":(5,5,"left"),"suspicion":(-6,-11,"right"),"uncertainty":(5,-10,"left"),
              "insecurity":(5,4,"left"),"anticipation":(-6,-3,"right"),"anxiety":(-5,5,"right"),"frustration":(5,-10,"left")},
     "olmo3_think":{"nervousness":(5,5,"left"),"desperation":(5,-10,"left"),"anxiety":(-5,5,"right"),"calm":(-6,4,"right")}}
fig,axs=plt.subplots(1,2,figsize=(9.0,3.6),constrained_layout=True)
for ax,m in zip(axs,["qwen3","olmo3_think"]):
    d=R['map_study'][m]; pc=np.array(d['pc']); ex=d['explained']
    v=R['validity'][m]; use=np.array(v['validated'])[:,v['layers'].index(d['layer'])]
    ax.axhline(0,color="#e2e1dc",lw=0.8,zorder=0); ax.axvline(0,color="#e2e1dc",lw=0.8,zorder=0)
    for i,e in enumerate(EMO):
        x,y=pc[i]
        ax.scatter([x],[y],s=28,facecolor="#2a78d6" if use[i] else "white",edgecolor="#2a78d6",lw=1.2,zorder=3)
        dx,dy,ha=OFF[m].get(e,(5,5,"left"))
        ax.annotate(e.replace("_"," "),(x,y),xytext=(dx,dy),textcoords="offset points",ha=ha,fontsize=6.6,
                    color="#0b0b0b" if use[i] else "#898781",style="normal" if use[i] else "italic")
    ax.set_title(f"{NAME[m]} · layer {d['layer']}",loc="left",fontsize=8.5)
    ax.set_xlabel(f"PC1 ({ex[0]*100:.0f}%)"); ax.set_ylabel(f"PC2 ({ex[1]*100:.0f}%)")
    for s in ("top","right"): ax.spines[s].set_visible(False)
    ax.margins(x=0.12,y=0.1)
fig.savefig("fig1_map.png",dpi=220)
from PIL import Image; print(Image.open("fig1_map.png").size)
