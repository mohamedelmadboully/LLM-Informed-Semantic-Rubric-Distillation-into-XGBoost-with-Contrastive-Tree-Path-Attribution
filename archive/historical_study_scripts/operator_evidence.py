from pathlib import Path
import sys,re,json,hashlib
import numpy as np
D=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(D.parent/'ChatGPT_Experiments'))
import run as b
df,x,y,_=b.prepare_observable_dataset(str(b.R/'datasets/otrf_test_95k.parquet'))
hits={}
commands=set()
for path in sorted((b.R/'datasets/raw/otrf/datasets/atomic/_metadata').glob('*.yaml')):
    doc=path.read_text(encoding='utf8')
    links=set(re.findall(r'datasets/atomic/windows/[^\s]+?\.(?:zip|tar\.gz)',doc))
    for command in re.findall(r'(?mi)^\s*\(Empire:[^\n)]+\)\s*>\s*(?:scriptcmd|shell)\s+([^\r\n]+)',doc):
        command=' '.join(command.lower().split())
        if len(command)<20:continue
        commands.add((path.name,command))
        for i in df.index[df.scenario_file.isin(links)]:
            for col in ('process_command_line','script_block_text'):
                val=df.at[i,col]
                if isinstance(val,str) and command in ' '.join(val.lower().split()):
                    hits.setdefault(i,dict(event_id=df.at[i,'event_id'],source=path.name,field=col,command_sha256=hashlib.sha256(command.encode()).hexdigest()))
out=dict(documented_commands=len(commands),matched_events=len(hits),cases=[])
if hits:
    ix=list(hits)
    p=b.margins(x[ix]).argmax(1)
    for i,c in zip(ix,p):out['cases'].append(dict(**hits[i],student=int(c),rubric=int(y[i])))
(D/'operator_evidence.json').write_text(json.dumps(out,indent=2))
