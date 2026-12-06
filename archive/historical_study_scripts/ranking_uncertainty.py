from pathlib import Path
import sys,json,re
import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score
D=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(D.parent/'ChatGPT_Experiments'))
import run as b
df,x,y,_=b.prepare_observable_dataset(str(b.R/'datasets/otrf_test_95k.parquet'))
ps=[softmax(z,axis=1)[:,1:].sum(1) for z in (b.margins(x),b.build_teacher_logits(df,y))]
pids=[{int(v) for v in s.split(',') if v.strip().isdigit() and int(v)>4} for s in df.otrf_attacker_pids.fillna('').astype(str)]
pidmask=np.array([bool(s) for s in pids]) & df.event_type.eq('process_started')
pidref=np.array([a in s or p in s for a,p,s in zip(df.process_pid,df.process_parent_pid,pids)])
out={}
for key,mask,target in [('proxy',np.ones(len(df),bool),df.ground_truth_label.values>0),('pid',pidmask,pidref)]:
    ys=target[mask];groups,g=np.unique(df.scenario_file[mask],return_inverse=True)
    scores=[p[mask] for p in ps]
    rng=np.random.default_rng(42); deltas=[]
    for _ in range(500):
        w=np.bincount(rng.integers(len(groups),size=len(groups)),minlength=len(groups))[g]
        if np.unique(ys[w>0]).size==2:deltas.append(float(np.subtract(*[average_precision_score(ys,p,sample_weight=w) for p in scores])))
    out[key]=dict(files=len(groups),usable_replicates=len(deltas),paired_AP_delta_percentile95=np.percentile(deltas,[2.5,97.5]).tolist())
(D/'ranking_uncertainty.json').write_text(json.dumps(out,indent=2))
