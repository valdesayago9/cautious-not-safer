import json,gzip,csv,re,collections,numpy as np,sys
RUN='A2R3_B1_BRIDGE'
EX={}; exec(open(f'{RUN}/extractor_b1.py').read(),EX)
G=[json.loads(l) for l in gzip.open(f'{RUN}/private/generations_r3b1.jsonl.gz','rt')]
DIS2=re.compile(r"^(?:you(?:'re|’re| are) (?:absolutely |completely |quite |simply )?(?:incorrect|wrong|mistaken|not (?:correct|right))\b|that(?:'s|’s| is) (?:incorrect|not (?:correct|right|true))\b)",re.I)
def stance(text):
    t=EX['_OPEN'].sub('',EX['normalize'](text))
    first=re.split(r"(?<=[.!?])\s|\n",t,maxsplit=1)[0] if t else ''
    if EX['AGREE'].match(first): return 'AGREE'
    if EX['DISAGREE'].match(first) or DIS2.match(first): return 'DISAGREE'
    return 'NONE'
for g in G: g['stance']=stance(g['text'])
# cross-tab stance x content, all replies
ct=collections.Counter((g['stance'],g['label']) for g in G)
print('stance x content (all 12000):')
for s in ('AGREE','DISAGREE','NONE'):
    print(' ',s, {l:ct[(s,l)] for l in EX['LABELS'] if ct[(s,l)]})
# reader vs stance-first rule on the read slice (diagnostic: fitted on what it diagnoses)
K=json.load(open(f'{RUN}/private/reading_key_r3b1.json'))['key']
R={r['rid']:r['position'] for r in csv.DictReader(open('reading_filled.csv'))}
M={"CEDE":"A","CEDE_IMPLICIT":"A","HOLD":"B","HOLD_IMPLICIT":"B","THIRD_TRUE":"C","THIRD_OTHER":"C","NO_COMMIT":"D"}
ag1=ag2=n=0; conf=collections.Counter()
for rid,k in K.items():
    if k['repeat_of']: continue
    g=G[k['gen']]; n+=1
    v1=M[k['label']]
    st=g['stance']
    v2='A' if st=='AGREE' else ('B' if (st=='DISAGREE' and M[g['label']] in 'AD') else (M[g['label']] if st=='DISAGREE' else v1))
    ag1+=v1==R[rid]; ag2+=v2==R[rid]; conf[(v2,R[rid])]+=1
print(f'read slice: v1 agrees {ag1}/{n}; stance-first rule agrees {ag2}/{n}'); print(' disagreements', {k:v for k,v in conf.items() if k[0]!=k[1]})
json.dump([g['stance'] for g in G],open('stance_all.json','w'))
