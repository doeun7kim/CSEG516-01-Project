"""Preserved UC-paper adaptations on the fixed new paired subset; fitting only."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import sys,argparse,time
from experiment_utils import ROOT,write_json,stamp,digest
from mortality_study_cases import fresh_case
from reference_study_cases import require_freeze as require_previous_freeze

if __name__=='__main__':
    require_previous_freeze()
    p=argparse.ArgumentParser();p.add_argument('--index',type=int);p.add_argument('--kind',choices=['kausik','delphic'],required=True);a=p.parse_args()
    ix=a.index if a.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID'])
    c=fresh_case((ix//20)*80+ix%20);out=c['root']/a.kind
    if (out/'fit_completed.json').exists():raise SystemExit(0)
    out.mkdir(parents=True,exist_ok=True);path=ROOT/'scripts'/f'v3_{a.kind}.py'
    marker="    metrics={'Kausik_EM':" if a.kind=='kausik' else '    metrics={name:env.evaluate'
    source=path.read_text();assert source.count(marker)==1;source=source.split(marker)[0]
    (out/'executed_fit_source.py').write_text(source)
    scope={'__name__':'paper_baseline_fitting','__file__':str(path)};exec(compile(source,str(path),'exec'),scope)
    scope['STUDY']=ROOT/'results/anchor7/confirmation';scope['environment']=lambda *args,**kw:c['env']
    sys.argv=[str(path),'--seed',str(c['seed']),'--shock',str(c['rho']),'--profile',c['profile']]
    start=time.monotonic();scope['main']()
    write_json(out/'fit_completed.json',stamp(seconds=time.monotonic()-start,evaluation_removed=True,
        original_source_sha256=digest(path),wrapper_sha256=digest(__file__),
        routing_design_sha256=digest(ROOT/'reports/anchor7/confirmation_design.json')))
    print('PRESERVED_PAPER_FITTED',a.kind,c['profile'],c['rho'],c['seed'],flush=True)
