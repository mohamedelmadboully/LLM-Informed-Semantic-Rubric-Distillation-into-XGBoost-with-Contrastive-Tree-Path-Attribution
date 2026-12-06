"""Usage: python agreement.py original|supplement A.csv B.csv"""
import sys
import pandas as pd
from sklearn.metrics import cohen_kappa_score
cohort,a,b=sys.argv[1:]
prefix={'original':'C','supplement':'S'}[cohort]
expected={f'{prefix}{i:03}' for i in range(1,121)}
labels=['BENIGN','SUSPICIOUS','MALICIOUS','INSUFFICIENT_EVIDENCE']
def read(path):
    df=pd.read_csv(path).set_index('case_id')
    s=df.severity.str.strip().str.upper()
    if not s.index.is_unique or set(s.index)!=expected or not s.isin(labels).all():raise ValueError('120 complete distinct valid ratings required')
    return s.sort_index()
x,y=read(a),read(b)
print(pd.crosstab(x,y).reindex(index=labels,columns=labels,fill_value=0))
print('Agreement', (x==y).mean(), 'Unweighted Cohen kappa',cohen_kappa_score(x,y,labels=labels))
