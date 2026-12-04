"""Shared data, probability, and statistical utilities."""
import os
import json, hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'results/validation3'
REPORT = ROOT / 'reports/validation3'
MODELS = ROOT / 'models/validation3'
for folder in (STUDY, REPORT, MODELS):
    folder.mkdir(parents=True, exist_ok=True)

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=lambda x: x.item() if hasattr(x, 'item') else str(x)))
    temporary.replace(path)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def stamp(**kwargs):
    excluded = {'utc', 'date', 'timestamp', 'created_at', 'updated_at',
                'generated_at', 'started_at', 'finished_at', 'completed_at'}
    metadata = {key: value for key, value in kwargs.items()
                if key.lower() not in excluded
                and not key.lower().endswith(('_utc', '_date', '_timestamp', '_datetime'))}
    return dict(slurm_job_id=os.environ['SLURM_JOB_ID'], **metadata)

def holm(p):
    p=np.asarray(p,float); order=np.argsort(p); ans=np.empty(len(p))
    ans[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return ans

def paired_summary(d):
    from scipy import stats
    d=np.asarray(d,float); n=len(d); se=float(d.std(ddof=1)/np.sqrt(n))
    margin=stats.t.ppf(.975,n-1)*se
    p=float(stats.ttest_1samp(d,0).pvalue) if se>1e-14 else (1. if abs(d.mean())<1e-14 else float('nan'))
    return dict(n=n, difference=float(d.mean()), sd=float(d.std(ddof=1)), se=se,
                ci95_low=float(d.mean()-margin), ci95_high=float(d.mean()+margin), raw_p=p,
                wins=int((d>1e-10).sum()), losses=int((d<-1e-10).sum()), ties=int((abs(d)<=1e-10).sum()))

def signflip(d, seed=88031, randomizations=100000):
    """Sensitivity test: exact under sign-exchangeability, not merely a mean null."""
    d=np.asarray(d,float); d=d[np.abs(d)>1e-12]
    if not len(d): return 1., 'all_ties'
    observed=abs(d.sum()); hit=0; total=0
    if len(d)<=20:
        count=2**len(d)
        for start in range(0,count,8192):
            bits=(np.arange(start,min(start+8192,count),dtype=np.uint64)[:,None]>>np.arange(len(d),dtype=np.uint64))&1
            val=(2*bits.astype(float)-1)@d
            hit+=int((abs(val)>=observed-1e-12).sum());total+=len(val)
        return hit/total,'exact_signflip'
    rng=np.random.default_rng(seed)
    for start in range(0,randomizations,8192):
        size=min(8192,randomizations-start)
        val=(2*rng.integers(2,size=(size,len(d)))-1)@d
        hit+=int((abs(val)>=observed-1e-12).sum());total+=size
    return (hit+1)/(total+1),'random_signflip'

def two_way_bootstrap(matrix, repetitions=20000, seed=781):
    """Crossed PFN-training-run x test-log-seed product-weight bootstrap.

    Conditions must already be aggregated with fixed weights. The returned
    interval is approximate, and never treats the matrix cells as iid runs.
    """
    x=np.asarray(matrix,float);r,n=x.shape;rng=np.random.default_rng(seed)
    samples=[]
    for start in range(0,repetitions,1000):
        b=min(1000,repetitions-start)
        wr=rng.multinomial(r,np.ones(r)/r,size=b)/r
        wc=rng.multinomial(n,np.ones(n)/n,size=b)/n
        samples.extend(np.einsum('br,rn,bn->b',wr,x,wc))
    samples=np.asarray(samples);est=x.mean();center=samples-est
    p=(1+np.sum(abs(center)>=abs(est)))/(repetitions+1)
    return dict(difference=float(est),ci95_low=float(np.quantile(samples,.025)),
                ci95_high=float(np.quantile(samples,.975)),raw_p=float(p),
                training_runs=r,log_seeds=n),samples
