"""Coordinator-only. Run from the project. Write private materials outside the upload bundle."""
from pathlib import Path
import pandas as pd

folder=Path(__file__).resolve().parent
df=pd.read_parquet(folder.parents[1]/'datasets/otrf_test_observable.parquet')
sample=df.sample(120,random_state=20261205).copy()
sample['case_id']=[f'C{i:03}' for i in range(1,len(sample)+1)]
out=folder.parents[1]/'private_review_cases'
out.mkdir(exist_ok=True)
fields=['case_id','timestamp','channel','event_code','event_type','action','process_name',
        'process_executable','process_parent_name','process_command_line','script_block_text',
        'target_image','registry_key','registry_value_data','network_remote_port','dns_domain']
sample[fields].to_json(out/'cases.jsonl',orient='records',lines=True,force_ascii=False)
sample[['case_id','event_id','scenario_file']].to_csv(out/'coordinator_key.csv',index=False)
sample[['case_id']].assign(severity='',evidence='',technique='',context_requested='').to_csv(out/'rating_form.csv',index=False)
