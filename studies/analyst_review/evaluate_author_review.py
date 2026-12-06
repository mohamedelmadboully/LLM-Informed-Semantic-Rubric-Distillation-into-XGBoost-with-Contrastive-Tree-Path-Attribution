"""Run with private case ratings and the supplied frozen model.
Usage: python studies/analyst_review/evaluate_author_review.py --key private_review_cases/coordinator_key.csv --review private_review_cases/review.csv
Uses the existing retrospective benchmark's margin implementation, not a fresh fit.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, average_precision_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--key', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('private_author_review_results'))
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"reproducibility"))
    import corpus_audit as b
    key = pd.read_csv(args.key, dtype=str)
    review = pd.read_csv(args.review, dtype=str)
    for table in (key, review):
        if len(table) != 120 or table.case_id.isna().any() or not table.case_id.is_unique:
            raise ValueError('Expected 120 unique case IDs')
    if set(key.case_id) != set(review.case_id) or not key.event_id.is_unique:
        raise ValueError('Review/key mismatch')
    sha = hashlib.sha256(b.modelpath.read_bytes()).hexdigest()
    expected = '94aff9095f2ff5a2dbb8908672cbd6166d95177113d7378bec03fd60150267be'
    if sha != expected:
        raise ValueError('Model hash differs from previously reported frozen model: '+sha)
    df,x,y,_ = b.prepare_observable_dataset(str(b.R/'datasets/otrf_test_95k.parquet'))
    df = df.reset_index(drop=True)
    if not df.event_id.is_unique:
        raise ValueError('Nonunique event IDs in benchmark')
    lookup = df[['event_id','scenario_file']].assign(row_index=np.arange(len(df)))
    rows = key.merge(review[['case_id','severity']],on='case_id',validate='one_to_one').merge(lookup,on=['event_id','scenario_file'],how='left',validate='one_to_one')
    if rows.row_index.isna().any():
        raise ValueError('Some review events not in benchmark')
    idx = rows.row_index.to_numpy(dtype=int)
    labels = ['BENIGN','SUSPICIOUS','MALICIOUS']
    rows['severity'] = rows.severity.str.strip().str.upper()
    if not rows.severity.isin(labels+['INSUFFICIENT_EVIDENCE']).all():
        raise ValueError('Invalid or missing review severity')
    keep = rows.severity.isin(labels).to_numpy()
    truth = rows.loc[keep,'severity'].map(dict(zip(labels,range(3)))).to_numpy(dtype=int)
    result = {'reference':'single author-led retrospective annotation', 'model_sha256':sha,'n_reviewed':len(rows),'n_scored':int(keep.sum()),'coverage':float(keep.mean()),'class_counts':rows.severity.value_counts().to_dict(),'scenario_count':int(rows.scenario_file.nunique()),'methods':{},'note':'Uses existing benchmark margin implementation; does not independently validate base margins or missing-value handling. No independent analyst labels.'}
    for method,z in [('student',b.margins(np.asarray(x)[idx])),('rubric',np.asarray(b.build_teacher_logits(df,y))[idx])]:
        p = softmax(z,axis=1)
        pred = p.argmax(axis=1)
        for j,name in enumerate(labels): rows[f'{method}_p_{name.lower()}'] = p[:,j]
        rows[f'{method}_prediction'] = [labels[i] for i in pred]
        result['methods'][method] = {'accuracy':accuracy_score(truth,pred[keep]),'macro_f1':f1_score(truth,pred[keep],labels=[0,1,2],average='macro',zero_division=0),'confusion_matrix':confusion_matrix(truth,pred[keep],labels=[0,1,2]).tolist(),'classification_report':classification_report(truth,pred[keep],labels=[0,1,2],target_names=labels,output_dict=True,zero_division=0),'binary_alert_ap':average_precision_score(truth>0,p[keep,1:].sum(axis=1)) if len(np.unique(truth>0))==2 else None}
    result['confusion_matrix_order']=labels
    args.out.mkdir(parents=True,exist_ok=True)
    rows.drop(columns=['row_index']).to_csv(args.out/'review_predictions.csv',index=False)
    (args.out/'review_metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
