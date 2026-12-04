# Project adaptation. Sources: README.md#baselines-and-external-code.
"""Fit the Delphic adaptation on oxygen/glucose mechanism datasets."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Use Slurm'
import sys,time
from experiment_utils import ROOT,write_json,stamp,digest
from sparse_model_cases import case

index=int(os.environ['SLURM_ARRAY_TASK_ID']);c=case(60+index,20)
out=c['root']/'delphic'
if (out/'fit_completed.json').exists():raise SystemExit(0)
out.mkdir(parents=True,exist_ok=True)
path=ROOT/'scripts/delphic_world_models.py';source=path.read_text().split('    metrics={name:env.evaluate')[0]
(out/'executed_fit_source.py').write_text(source)
scope={'__name__':'anchor6_delphic_fit','__file__':str(path)}
exec(compile(source,str(path),'exec'),scope)
scope['STUDY']=ROOT/'results/anchor4';scope['environment']=lambda *args,**kwargs:c['env']
sys.argv=[str(path),'--seed',str(c['seed']),'--shock',str(c['rho']),'--profile','external']
start=time.time();scope['main']()
write_json(out/'fit_completed.json',stamp(seconds=time.time()-start,evaluation_removed=True,source_sha256=digest(path),wrapper_sha256=digest(__file__)))
