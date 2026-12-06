"""Retrospective audit of the frozen artifact on supplied normalized Parquet files.
Writes NEW results to reruns/, never to archived results. Requires pyarrow.
The forensic and PID references are proxies, not independent malicious-intent labels.
"""
from pathlib import Path
import sys, json, hashlib, re
import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, confusion_matrix
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'ml_pipeline'))
from stage1_soft_distillation import prepare_observable_dataset, build_teacher_logits
modelpath=R/'models/xgb_v1_soft_kd.json'
EXPECTED='94aff9095f2ff5a2dbb8908672cbd6166d95177113d7378bec03fd60150267be'
if hashlib.sha256(modelpath.read_bytes()).hexdigest()!=EXPECTED: raise ValueError('Frozen model SHA-256 mismatch')
model=json.loads(modelpath.read_text()); names=model['feature_names']; trees=model['trees']
def margins(x):
    """Preserve the historical float64 threshold semantics for archived artifacts."""
    unique, inverse = np.unique(np.asarray(x,dtype=np.float64),axis=0,return_inverse=True)
    if not np.isfinite(unique).all(): raise ValueError('Nonfinite features are out of scope')
    out=np.zeros((len(unique),3))
    for tree in trees:
        c=tree['class']; nodes={n['id']:n for n in tree['nodes']}
        def walk(pos, ids):
            if len(ids)==0:return
            n=nodes[pos]
            if n['feature']<0: out[ids,c]+=n['value'][c]
            else:
                left=unique[ids,n['feature']]<n['threshold']
                walk(n['left'],ids[left]);walk(n['right'],ids[~left])
        walk(0,np.arange(len(unique)))
    return out[inverse]
def metrics(y,p):
    return dict(macro_f1=float(f1_score(y,p,labels=[0,1,2],average='macro',zero_division=0)),confusion=confusion_matrix(y,p,labels=[0,1,2]).tolist())
def ranking(y,scores,groups):
    result={k:{'AP':float(average_precision_score(y,s)),'AUROC':float(roc_auc_score(y,s))} for k,s in scores.items()}
    files,idx=np.unique(groups,return_inverse=True);rng=np.random.default_rng(42);deltas=[]
    for _ in range(500):
        w=np.bincount(rng.integers(len(files),size=len(files)),minlength=len(files))[idx]
        if np.unique(y[w>0]).size!=2:continue
        deltas.append(float(average_precision_score(y,scores['student'],sample_weight=w)-average_precision_score(y,scores['rubric'],sample_weight=w)))
    result['bootstrap']={'groups':len(files),'replicates':len(deltas),'paired_AP_delta_95_interval':np.percentile(deltas,[2.5,97.5]).tolist() if deltas else None}
    return result
def main():
    df,x,y,_=prepare_observable_dataset(str(R/'datasets/otrf_test_95k.parquet'))
    z=margins(x);rubric=build_teacher_logits(df,y);ref=df.ground_truth_label.to_numpy()
    result={'scope':'New retrospective audit; proxy labels only','model_sha256':EXPECTED,'n':len(df),'student_rubric_agreement':float(np.mean(z.argmax(1)==rubric.argmax(1))),'classification':{key:{'student':metrics(t,z.argmax(1)),'rubric':metrics(t,rubric.argmax(1))} for key,t in [('repaired',y),('forensic_proxy',ref)]}}
    p={'student':softmax(z,axis=1)[:,1:].sum(1),'rubric':softmax(rubric,axis=1)[:,1:].sum(1)}
    result['ranking_proxy']=ranking(ref>0,p,df.scenario_file.to_numpy())
    pids=[{int(v) for v in s.split(',') if v.strip().isdigit() and int(v)>4} for s in df.otrf_attacker_pids.fillna('').astype(str)]
    mask=np.array([bool(s) for s in pids])&df.event_type.eq('process_started').to_numpy()
    linked=np.array([a in s or b in s for a,b,s in zip(df.process_pid,df.process_parent_pid,pids)])
    result['ranking_pid']={'n':int(mask.sum()),'positives':int(linked[mask].sum()),'scores':ranking(linked[mask],{k:v[mask] for k,v in p.items()},df.scenario_file.to_numpy()[mask])}
    result['random_feature_loss']=[]
    for seed in (42,123,456):
        draws=np.random.default_rng(seed).random(x.shape)
        for rate in (.05,.1,.2):
            v=x.copy();v[draws<rate]=0;pred=margins(v).argmax(1)
            result['random_feature_loss'].append(dict(seed=seed,zero_probability=rate,changed_labels=int(np.sum(pred!=z.argmax(1))),clean=metrics(y,pred),proxy=metrics(ref,pred)))
    out=R/'reruns/corpus_audit.json';out.parent.mkdir(exist_ok=True);out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(out)
if __name__=='__main__':main()
