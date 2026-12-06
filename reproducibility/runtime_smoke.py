"""Synthetic regression tests for the exported model and new export format.
No telemetry is used. This is not a detection-accuracy or historical latency experiment.
Run from any directory with Go and requirements installed (Parquet is not needed).
"""
from pathlib import Path
import hashlib, json, subprocess, tempfile, platform, sys, os
import numpy as np
import xgboost as xgb
from scipy.special import softmax
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ml_pipeline'))
from stage1_soft_distillation import BEHAVIORAL_FEATURES, export_cover_enriched_go_json, make_soft_kd_objective
CLASSES = ['BENIGN', 'SUSPICIOUS', 'MALICIOUS']

def command(args, **kwargs):
    return subprocess.run(args, cwd=ROOT, check=True, **kwargs)

def independent_reference(model, rows):
    """Direct dictionary traversal of serialized nodes; recompute cover-weighted EVs."""
    raw = json.loads(model.read_text())
    X = np.asarray(rows, dtype=np.float32 if raw.get('native_float32') else np.float64)
    phi = np.zeros((len(X), 3, len(BEHAVIORAL_FEATURES)))
    z = np.tile(raw['base_score'], (len(X), 1)).astype(float)
    roots = np.array(raw['base_score'], dtype=float)
    for t in raw['trees']:
        nodes = {n['id']: n for n in t['nodes']}; c = t['class']; ev = {}
        def evaluate(i):
            n = nodes[i]; cov = n.get('cover', 1.0) or 1.0
            if n['feature'] < 0:
                v = n['value'][c]
            else:
                l, a = evaluate(n['left']); r, b = evaluate(n['right'])
                v = (l*a + r*b)/(a+b)
            ev[i] = v
            return v, cov
        roots[c] += evaluate(0)[0]
        for k, x in enumerate(X):
            i = 0
            while nodes[i]['feature'] >= 0:
                n = nodes[i]; f = n['feature']; child = n['left'] if float(x[f]) < n['threshold'] else n['right']
                phi[k, c, f] += ev[child]-ev[i]; i = child
            z[k, c] += nodes[i]['value'][c]
    p = softmax(z, axis=1); labels = p.argmax(1); ref = np.where(labels==0, 2, 0); row = np.arange(len(X))
    return p, phi[row, labels]-phi[row, ref], z, roots

def evaluate(binary, model, rows, folder):
    inp = folder/'samples.json'; out = folder/'result.json'
    inp.write_text(json.dumps({'samples':np.asarray(rows).tolist()}))
    command([str(binary), '--model', str(model), '--bench-in', str(inp), '--bench-out', str(out), '--repeat', '3'], capture_output=True, text=True)
    records = json.loads(out.read_text())['results']
    p = np.array([[r['probabilities'][c] for c in CLASSES] for r in records]); delta = np.array([r['all_contrast_deltas'] for r in records])
    expected, expected_delta, z, roots = independent_reference(model, rows)
    labels = np.array([r['pred_class'] for r in records]); ref = np.array([r['contrast_base_class'] for r in records])
    bad_hints = sum(1 for r in records for hint in r['top_reasons'] if hint['mitre'] and (r['pred_class']==0 or hint['value']<=0 or hint['delta']<=0))
    contrast_error = float(np.max(np.abs(delta.sum(1)-((z[np.arange(len(rows)),labels]-z[np.arange(len(rows)),ref])-(roots[labels]-roots[ref])))))
    result = {'samples':len(rows),'trees':len(json.loads(model.read_text())['trees']), 'max_probability_error_vs_python_export':float(np.max(np.abs(p-expected))), 'max_attribution_error_vs_python_export':float(np.max(np.abs(delta-expected_delta))), 'decision_mismatches':int(np.sum(labels!=expected.argmax(1))), 'max_contrast_completeness_error':contrast_error, 'invalid_mitre_hints':bad_hints}
    assert result['decision_mismatches']==0 and bad_hints==0
    assert result['max_probability_error_vs_python_export']<1e-10 and result['max_attribution_error_vs_python_export']<1e-10 and contrast_error<1e-10, result
    return result, p, delta, labels, ref

def main():
    rng = np.random.default_rng(20261206)
    rows = rng.uniform(0,1,(128,21))*np.array([1,1,1,1600,8,50,1,12,1,5000,8,1,500,1,1,65535,1,1,200,8,12])
    for i in [0,1,2,5,6,7,8,11,13,14,15,16,17,18,20]: rows[:,i]=np.floor(rows[:,i]+.5)
    rows[0]=0
    with tempfile.TemporaryDirectory() as td:
        folder=Path(td); suffix='.exe' if os.name=='nt' else ''; binary=folder/('inference'+suffix); extractor=folder/('extract'+suffix)
        command(['go','build','-o',str(binary),'./go_runtime/inference'])
        command(['go','build','-o',str(extractor),'./go_runtime/extraction'])
        archived={}
        for name in ['xgb_v1_baseline.json','xgb_v1_hard_kd.json','xgb_v1_soft_kd.json']:
            model=ROOT/'models'/name
            archived[name]=evaluate(binary,model,rows,folder)[0]
            archived[name]['sha256']=hashlib.sha256(model.read_bytes()).hexdigest()
        # Validate new export against native XGBoost for finite inputs, including the training rows at split boundaries.
        x=rng.normal(size=(240,21)).astype(np.float32); y=np.repeat([0,1,2],[120,80,40]); rng.shuffle(y)
        x[:,0]+=y*1.5; x[:,1]-=y*.8
        d=xgb.DMatrix(x,label=y,feature_names=BEHAVIORAL_FEATURES)
        params=dict(num_class=3,objective='multi:softprob',max_depth=3,eta=.25,tree_method='hist',seed=42,nthread=1)
        new={}
        for name,objective in [('hard',None),('soft',make_soft_kd_objective(.9*np.eye(3)[y]+.1/3))]:
            bst=xgb.train(params,d,num_boost_round=12,obj=objective)
            model=folder/(name+'.json'); export_cover_enriched_go_json(bst,model,'synthetic-'+name)
            result,p,delta,labels,ref=evaluate(binary,model,x,folder)
            native=bst.predict(d,output_margin=True); native_p=softmax(native,axis=1); approx=bst.predict(d,pred_contribs=True,approx_contribs=True,strict_shape=True)
            native_delta=approx[np.arange(len(x)),labels,:-1]-approx[np.arange(len(x)),ref,:-1]
            result.update(max_probability_error_vs_native=float(np.max(abs(p-native_p))),max_approx_contribution_error_vs_native=float(np.max(abs(delta-native_delta))),native_decision_mismatches=int(np.sum(labels!=native_p.argmax(1))))
            assert result['max_probability_error_vs_native']<1e-5 and result['max_approx_contribution_error_vs_native']<1e-5 and result['native_decision_mismatches']==0,result
            new[name]=result
        # Intra-event cross-channel and trusted-process handling smoke cases.
        fixtures=[({'process_name':'notepad.exe','process_command_line':'notepad.exe'}, {'suspicious_token_hits':0,'cmdline_has_base64_pattern':0}),({'process_name':'powershell.exe','script_block_text':'whoami'}, {'suspicious_token_hits':1}),({'process_name':'powershell.exe','script_block_text':'A'*40}, {'cmdline_has_base64_pattern':1}),({'process_name':'svchost.exe','registry_key':r'HKCU\Software\Microsoft\Windows\CurrentVersion\Run'}, {'persistence_reg_hit':0}),({'process_name':'notepad.exe','registry_key':r'HKCU\Software\Microsoft\Windows\CurrentVersion\Run'}, {'persistence_reg_hit':1}),({'process_name':'notepad.exe','process_executable':r'C:\Users\Public\notepad.exe'}, {'suspicious_path_hit':1})]
        inp='\n'.join(json.dumps(event) for event,_ in fixtures)+'\n'
        output=command([str(extractor),'--normalized'],input=inp,capture_output=True,text=True).stdout
        records=[json.loads(line) for line in output.splitlines()]
        assert len(records)==len(fixtures)
        for record,(_,expected) in zip(records,fixtures):
            for key,value in expected.items(): assert record[key]==value,(key,record[key],value)
        invalid=folder/'invalid.json'; invalid.write_text(json.dumps({'samples':[[0.0]]})); assert subprocess.run([str(binary),'--model',str(ROOT/'models/xgb_v1_soft_kd.json'),'--bench-in',str(invalid)],capture_output=True,cwd=ROOT).returncode!=0
    report={'scope':'Synthetic regression tests only; not detection accuracy, real corpus parity, or performance reproduction','seed':20261206,'platform':platform.platform(),'python':platform.python_version(),'go':command(['go','version'],capture_output=True,text=True).stdout.strip(),'xgboost':xgb.__version__,'numpy':np.__version__,'archived_models':archived,'fresh_native_exports':new,'extractor_fixtures_passed':len(fixtures),'invalid_dimension_rejected':True,'status':'PASS'}
    out=ROOT/'reruns/runtime_smoke.json'; out.parent.mkdir(exist_ok=True);out.write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
