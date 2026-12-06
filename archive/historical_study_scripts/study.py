from pathlib import Path
import sys,tempfile,subprocess,json,re,os
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
D=Path(__file__).resolve().parent
R=D.parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(R/'ChatGPT_Experiments'))
import run as base
from scipy.special import softmax
src=(R/'scripts/extract_sentinelx_events.go').read_text()
regs={'semanticBase64':base.RE_B64,'semanticMal':base.RE_MAL_TOK,'semanticSusp':base.RE_SUSP_TOK,'semanticReg':base.PERSIST_RE}
decl='\n'.join('var '+k+' = regexp.MustCompile('+json.dumps(v.pattern)+')' for k,v in regs.items())
trusted=','.join(json.dumps(p)+':true' for p in sorted(base.TRUSTED_OS))
fix=r"""
    text := r.ProcessCommandLine+"\n"+r.ScriptBlockText+"\n"+r.RegistryValueData
    trusted := trustedNames[strings.ToLower(r.ProcessName)]
    r.CmdlineHasBase64Pattern = boolFloat(semanticBase64.MatchString(text))
    r.SuspiciousTokenHits = float64(2*len(semanticMal.FindAllStringIndex(text,-1))+len(semanticSusp.FindAllStringIndex(text,-1)))
    r.PersistenceRegHit = boolFloat(!trusted && semanticReg.MatchString(r.RegistryKey))
    r.TargetIsLsass = boolFloat((r.TargetIsLsass>0 && !trusted)||(strings.Contains(strings.ToLower(text),"lsass") && r.SuspiciousTokenHits>0))
    r.SuspiciousPathHit = boolFloat(semanticPath.MatchString(exe))
"""
end=src.index('\n}',src.index('func computeGoExactFeatures'))
fixed=src[:end]+'\n'+fix+src[end:]+'\n'+decl+'\nvar trustedNames=map[string]bool{'+trusted+'}\n'+r'var semanticPath=regexp.MustCompile(`\\(temp|appdata|downloads|users\\public|desktop)\\`)'
(D/'extract_fixed.go').write_text(fixed)
df,x,y,_=base.prepare_observable_dataset(str(R/'datasets/otrf_test_95k.parquet'))
sample=df.sample(2500,random_state=42)
out={}
with tempfile.TemporaryDirectory() as tmp:
    t=Path(tmp)
    fields={name:field for field,name in re.findall(r'^\s*(\w+)\s+float64 .json:"([^"]+)"',src,re.M)}
    helper='package main\nimport("encoding/json";"os";"io")\nfunc main(){d:=json.NewDecoder(os.Stdin);e:=json.NewEncoder(os.Stdout);for{var r ExtractedRecord;err:=d.Decode(&r);if err==io.EOF{return};if err!=nil{panic(err)};computeGoExactFeatures(&r);if err=e.Encode([]float64{'+','.join('r.'+fields[n] for n in base.names)+'});err!=nil{panic(err)}}}'
    (t/'main.go').write_text(helper)
    for name,source,rows in [('old',src,sample),('fixed',fixed,df)]:
        (t/'extract.go').write_text(source.replace('func main()','func unusedMain()'))
        exe=t/'check.exe'
        subprocess.run(['go','build','-o',exe,'main.go','extract.go'],cwd=t,check=True)
        parts=[]
        for start in range(0,len(rows),2000):
            raw=rows.iloc[start:start+2000].drop(columns=base.names).to_json(orient='records',lines=True).encode()
            result=subprocess.run([exe],input=raw,stdout=subprocess.PIPE,check=True)
            parts.extend(map(json.loads,result.stdout.splitlines()))
        gx=np.asarray(parts);px=rows[base.names].values
        diff=~np.isclose(px,gx,rtol=1e-6,atol=1e-7)
        gp=base.margins(gx).argmax(1); pp=base.margins(px).argmax(1)
        out[name]=dict(n=len(rows),feature_mismatch_rows=int(sum(diff.any(1))),prediction_changes=int(sum(gp!=pp)))
        if name=='old':
            cases=[dict(event_id=rows.iloc[i].event_id,python_class=int(pp[i]),go_class=int(gp[i]),differing_fields=list(np.array(base.names)[diff[i]])) for i in np.flatnonzero(gp!=pp)]
            (D/'48_cases.json').write_text(json.dumps(cases,indent=2))
preds={'student':softmax(base.margins(x),axis=1),'rubric':softmax(base.build_teacher_logits(df,y),axis=1)}
meta=df.otrf_attacker_pids.fillna('').astype(str)
pids=[set(map(int,re.findall(r'\d+',s))) for s in meta]
mask=np.array([bool(s) for s in pids]) & (df.event_type=='process_started').values
linked=np.array([a in s or b in s for a,b,s in zip(df.process_pid,df.process_parent_pid,pids)])
for key,target,m in [('forensic_alert',df.ground_truth_label.values>0,np.ones(len(df),bool)),('scenario_pid',linked,mask)]:
    out[key]=dict(n=int(sum(m)),positives=int(sum(target[m])),scores={})
    for name,p in preds.items():
        score=p[m,1:].sum(1)
        out[key]['scores'][name]=dict(AP=average_precision_score(target[m],score),AUROC=roc_auc_score(target[m],score))
(D/'results.json').write_text(json.dumps(out,indent=2))
print(out)
