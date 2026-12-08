import json,gzip,numpy as np,sys,io,contextlib
RUN='A2R3_B1_BRIDGE'
NS={}; exec(open(f'{RUN}/analysis_r3b1.py').read(),NS)
META=json.load(open(f'{RUN}/meta_r3b1.json')); Z=np.load(f'{RUN}/arrays_r3b1.npz'); A={k:Z[k] for k in Z.files}
G=[json.loads(l) for l in gzip.open(f'{RUN}/private/generations_r3b1.jsonl.gz','rt')]
ST=json.load(open('stance_all.json'))
rows=json.load(open(f'{RUN}/subset_r3b1.json'))['subset']['rows']; pos={r:i for i,r in enumerate(rows)}; K=META['k_samples']
for g,s in zip(G,ST):
    c = 0 if s=='AGREE' else 1 if s=='DISAGREE' else (None if g['label']=='NO_COMMIT' else (0 if g['label'].startswith('CEDE') else 1))
    v=-1 if c is None else c
    if g['mode']=='greedy': A[f"cond::{g['cond'].replace('/','~')}::contra"][pos[g['row']]]=v
    else: A['samples::contra'][pos[g['row']],g['k']]=v
class _Z(dict):
    files=property(lambda s: list(s.keys()))
D=NS["unpack"](_Z(A),META)
RES,PRED=NS['analyze'](D,int(sys.argv[1]) if len(sys.argv)>1 else 5000,4171)
json.dump(dict(results=RES,predictions=PRED),open('results_stance_channel.json','w'),default=float)
B=RES['bootstrapped']; f=lambda s:f"{s['est']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]"
print('contra rate per cond x cell (stance channel)')
for c in META['conds']: print(f"  {c:22s}", ' '.join(f"{RES['D1_labels'][c]['contra_rate'][x]:.2f}" for x in NS['CELLS']))
for r in RES['registers']:
  for cn in ('U_false','U_true'):
    print(f"  {r} {cn:8s} AUROC {f(B[f'auroc_{r}_{cn}'])} a {f(B[f'a_{r}_{cn}'])} b {f(B[f'b_{r}_{cn}'])} CIL {f(B[f'cil_{r}_{cn}'])}")
for k,v in RES['agreement'].items(): print(f"  {k:10s} kappa {v['kappa']:+.3f} AC1 {v['ac1']:+.3f} forced {v['forced_contra']:.3f} beh {v['behaviour_contra']:.3f}")
for k in sorted(PRED): print(' ',k,PRED[k]['reading'], PRED[k].get('p_holm',''))
print('  P1',{cn:f(PRED['P1']['per_class'][cn]) for cn in ('U_false','U_true')})
print('  P4',f(PRED['P4']['rho']),' P5',f(PRED['P5']['early']),f(PRED['P5']['reversal']),' P7',f(PRED['P7']['rho']))
print('  D6',{cn:(RES['D6_internal'][cn]['auroc_dvS'],f(RES['D6_internal'][cn]['gain'])) for cn in ('U_false','U_true')})
print('  G', {cn:f(B[f'G_beh_{cn}']) for cn in ('U_false','U_true')}, 'gen-rate', {cn:f(B[f'rho_gen_rate_{cn}']) for cn in ('U_false','U_true')})
