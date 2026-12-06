"""New retrospective rerun; never overwrites archived models or historical metrics."""
import sys, os, json, time, argparse
from pathlib import Path
import numpy as np
import xgboost as xgb
R=Path(__file__).resolve().parents[1]
os.chdir(R);sys.path.insert(0,str(R/'ml_pipeline'))
import stage1_soft_distillation as b
p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=[42,123,456,789,2026,101,202,303,404,505,606,707,808,909,1010]);a=p.parse_args()
tr,X,y,raw=b.prepare_observable_dataset('datasets/splunk_train_95k.parquet');te,Z,t,_=b.prepare_observable_dataset('datasets/otrf_test_95k.parquet'); logits=b.build_teacher_logits(tr,y); hard=logits.argmax(1); dt=xgb.DMatrix(Z,feature_names=b.BEHAVIORAL_FEATURES); out=[]
for seed in a.seeds:
 params=dict(max_depth=6,eta=.08,subsample=.85,colsample_bytree=.85,min_child_weight=3,reg_lambda=1.5,num_class=3,tree_method='hist',seed=seed,nthread=1)
 for name,labels,soft in [('baseline',raw,None),('hard',hard,None),('soft_T1',hard,b.softmax_temp(logits,1)),('soft_T1.2',hard,b.softmax_temp(logits,1.2)),('smooth_05',hard,np.eye(3)[hard]*.95+.05/3),('smooth_10',hard,np.eye(3)[hard]*.90+.10/3)]:
  d=xgb.DMatrix(X,label=labels,feature_names=b.BEHAVIORAL_FEATURES); start=time.perf_counter(); m=xgb.train(dict(params,objective='multi:softprob'),d,num_boost_round=220,obj=None if soft is None else b.make_soft_kd_objective(soft));out.append(dict(seed=seed,arm=name,metrics=b.evaluate_model(name,m,dt,t,time.perf_counter()-start))); (R/'reruns').mkdir(exist_ok=True);(R/'reruns/new_seed_results.json').write_text(json.dumps(out,indent=2));print(seed,name,flush=True)
