from pathlib import Path
import hashlib, json, os, platform, re, subprocess, sys, tempfile, time
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

D = Path(__file__).resolve().parent
R = D.parent
sys.path.insert(0, str(R))
# Load just the feature and rubric definitions, avoiding unrelated plotting imports.
import ast
source=ast.parse((R/'module1_soft_distillation.py').read_text(encoding='utf8'))
source.body=[node for node in source.body if isinstance(node,(ast.AnnAssign,ast.Assign)) or
             isinstance(node,ast.FunctionDef) and node.name in ('prepare_observable_dataset','build_teacher_logits')]
exec(compile(source,'module1_soft_distillation.py','exec'))

modelpath = R / 'models/xgb_soft_kd_v1.json'
model = json.loads(modelpath.read_text())
names = model['feature_names']
trees = model['trees']
def dump(name, data):
    (D/name).write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf8')
def metrics(y, pred):
    return dict(macro_f1=f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0),
                confusion=confusion_matrix(y,pred,labels=[0,1,2]).tolist())
def margins(x):
    unique, inverse = np.unique(np.asarray(x,dtype='float64'), axis=0, return_inverse=True)
    out = np.zeros((len(unique),3))
    for tree in trees:
        cls = tree['class']
        nodes = {n['id']:n for n in tree['nodes']}
        def walk(pos, ids):
            n=nodes[pos]
            if n['feature']<0:
                out[ids,cls]+=n['value'][cls]
            else:
                left=unique[ids,n['feature']]<n['threshold']
                walk(n['left'],ids[left]); walk(n['right'],ids[~left])
        walk(0,np.arange(len(unique)))
    return out[inverse]
def run(cmd, **kw):
    return subprocess.run(cmd,check=True,**kw)
def build(t):
    extractor=(R/'scripts/extract_sentinelx_events.go').read_text()
    fields={name:field for field,name in re.findall(r'^\s*(\w+)\s+float64 .json:"([^"]+)"',extractor,re.M)}
    for name,s in [('extract',extractor),('model',(R/'delta-xai.go').read_text())]:
        (t/(name+'.go')).write_text(s.replace('func main()',f'func unused{name}()'))
    vector='func vector(r *ExtractedRecord) []float64 {return []float64{'+','.join('r.'+fields[n] for n in names)+'}}'
    (t/'main.go').write_text((D/'runner.go').read_text()+'\n'+vector)
    run(['go','build','-o','go.exe','main.go','model.go','extract.go'],cwd=t)
    run(['g++','-std=c++17','-O2',str(D/'runtime.cpp'),'-o',str(t/'cpp.exe')])
def bench(t):
    def go(mode, data):
        return run([t/'go.exe',modelpath,mode],input=data,capture_output=True).stdout.splitlines()
    df,x,y,_=prepare_observable_dataset(str(R/'datasets/otrf_test_95k.parquet'))
    ref=df.ground_truth_label.to_numpy()
    direct=build_teacher_logits(df,y).argmax(1)
    z=margins(x); student=z.argmax(1)
    dump('rubric_comparison.json',dict(n=len(x),student_rubric_agreement=float(np.mean(student==direct)),
         scores={label:{arm:metrics(target,pred) for arm,pred in [('direct',direct),('student',student)]}
                 for label,target in [('clean',y),('forensic_proxy',ref)]}))
    # Uniform random telemetry loss, fixed before measuring flips.
    robustness=[]
    for seed in (42,123,456):
        rng=np.random.default_rng(seed)
        draws=rng.random(x.shape)
        for rate in (.05,.10,.20):
            degraded=x.copy(); degraded[draws<rate]=0
            pred=margins(degraded).argmax(1)
            robustness.append(dict(seed=seed,zero_probability=rate,changed_labels=int(sum(pred!=student)),
                                   proxy=metrics(ref,pred),clean=metrics(y,pred)))
    dump('telemetry_loss.json',robustness)
    sub=df.sample(min(2500,len(df)),random_state=42)
    # Strip every computed feature so no Go field retains a precomputed value.
    raw=sub.drop(columns=names).to_json(orient='records',lines=True).encode()
    gx=np.array([json.loads(s) for s in go('features',raw)])
    px=sub[names].to_numpy()
    differences=~np.isclose(px,gx,rtol=1e-6,atol=1e-7)
    dump('features.json',dict(n=len(sub),rows_different=int(differences.any(1).sum()),
        changed_predictions=int((margins(px).argmax(1)!=margins(gx).argmax(1)).sum()),
        per_feature=dict(zip(names,differences.sum(0).tolist())),seed=42))
    rows=px.tolist()
    g=json.loads(go('runtime',(json.dumps(rows)+'\n').encode())[0])
    with (t/'input').open('w') as fp:
        print(len(trees),len(rows),file=fp)
        for tree in trees:
            ns=sorted(tree['nodes'],key=lambda n:n['id'])
            offset={n['id']:i for i,n in enumerate(ns)}
            c=tree['class'];print(c,len(ns),file=fp)
            for n in ns: print(n['feature'],offset.get(n['left'],-1),offset.get(n['right'],-1),n['threshold'],n['value'][c] if n['value'] else 0,file=fp)
        for row in rows: print(*row,file=fp)
    lines=run([t/'cpp.exe',t/'input'],capture_output=True,text=True).stdout.splitlines()
    ct=list(map(float,lines[0].split()));cz=np.array([list(map(float,s.split())) for s in lines[1:]])
    dump('native.json',dict(n=len(rows),go_pass_mean_us=g['us'],cpp_pass_mean_us=ct,
        max_margin_difference=float(abs(cz-g['margins']).max()),python_go_max_margin_difference=float(abs(margins(px)-g['margins']).max()),
        cpp_version=run(['g++','--version'],capture_output=True,text=True).stdout.splitlines()[0],
        go_version=run(['go','version'],capture_output=True,text=True).stdout.strip(),host=platform.platform(),processor=platform.processor()))
    # Include file read, XML framing, IPC and receipt/decoding of explanations.
    paths=sorted((R/'datasets/raw/splunk').rglob('*.log'))
    paths=[p for p in paths if p.stat().st_size<=4_000_000 and b'<Event' in p.open('rb').read(1024)][:25]
    passes=[]
    for _ in range(4):
        proc=subprocess.Popen([t/'go.exe',modelpath,'xml'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        proc.stdin.write(b'"warmup"\n');proc.stdin.flush();assert proc.stdout.readline().strip()==b'null'
        tic=time.perf_counter(); durations=[];parsed=accepted=0
        for p in paths:
            for m in re.finditer(rb'<Event(?:\s|>).*?</Event>',p.read_bytes(),re.S):
                start=time.perf_counter_ns()
                payload=json.dumps(m[0].decode('utf-8-sig',errors='replace')).encode()+b'\n'
                proc.stdin.write(payload);proc.stdin.flush();response=json.loads(proc.stdout.readline())
                parsed+=1
                if response is not None:
                    assert 'top_reasons' in response;accepted+=1;durations.append((time.perf_counter_ns()-start)/1000)
        elapsed=time.perf_counter()-tic;proc.stdin.close();assert proc.wait()==0
        passes.append(dict(seconds=elapsed,framed=parsed,explained=accepted,frames_per_second=parsed/elapsed,
                           accepted_roundtrip_us_p50_p95=np.percentile(durations,[50,95]).tolist() if durations else []))
    dump('raw_replay.json',dict(files=[str(p.relative_to(R)) for p in paths],passes=passes))
    for prefix in ['third','supplement']:
        score_fixture(t,prefix)

def score_fixture(t,prefix):
    third=D/(prefix+'_input.tmp')
    if third.exists():
        with third.open('rb') as file:
            lines=run([t/'go.exe',modelpath,'xml'],stdin=file,capture_output=True).stdout.splitlines()
        from collections import Counter
        counts=Counter('unsupported' if s==b'null' else json.loads(s)['label'] for s in lines)
        assert len(lines)==sum(i['rows'] for i in json.loads((D/(prefix+'_sources.json')).read_text(encoding='utf-8-sig')))
        dump(prefix+'_results.json',dict(n=len(lines),outcomes=dict(counts)))
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        t=Path(tmp);build(t);bench(t)



