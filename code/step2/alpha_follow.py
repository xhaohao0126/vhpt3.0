"""Frozen comparisons and paired inference for the alpha study. Run from repo root."""
import csv
from pathlib import Path
import numpy as np
import torch
from alpha_validation import DEST, checks, decompose, DEVICE, ROOT, norm, ssim, TV, cache, train, digest, table, write_json, read
from confirm_candidates import models, SEEDS

OUT = DEST.parent / "alpha_follow_v1"
FULL, HIGH = 0.5339107513427734, 0.4700794219970703
KEYS = ['sino_mse','sino_ssim','fbp_mse','fbp_ssim','tv_mse','tv_ssim','outside']
def setup():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    return train.DifferentiableFBP().to(DEVICE), train.SSIMLoss().kernel.to(DEVICE), TV()

def arms(a,m):
    low,high,_=decompose(m-a)
    return dict(A=a,M50=m,low_00=m-low,low_01=m-.9*low,low_02=m-.8*low,
                full_match=m-(1-FULL)*(m-a),high_match=m-(1-HIGH)*high)

def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def score(ops,case,seed,mu,y,variants):
    fbp,k,tv=ops
    x=torch.cat(list(variants.values()))
    r=mu.repeat(len(variants),1,1,1)
    ref=y.repeat(len(variants),1,1,1)
    f=norm(fbp(x[:,None]))
    t=norm(next(tv.solve(x,[320]))[1][:,None])
    values=[]
    for z,truth in [(x[:,None],ref),(f,r),(t,r)]:
        values.extend([(z-truth).square().mean((1,2,3)),ssim(z,truth,k)])
    values.append(((x<0)|(x>1)).float().mean((1,2)))
    arr=torch.stack(values,1).cpu().numpy()
    assert np.isfinite(arr).all()
    return [dict(case=case+i%len(y),seed=seed,arm=list(variants)[i//len(y)],**dict(zip(KEYS,map(float,row)))) for i,row in enumerate(arr)]

def evaluate(ops,data,nets,variant=arms,b=6):
    mu,y,x=[data[k] for k in ('mu','sino_clean','sino_blur')]
    result=[]
    for seed in SEEDS:
        a,m=[torch.cat([nets[seed,key](z)[:,0] for z in x.split(4)]) for key in ('A','M50')]
        for i in range(0,len(x),b):
            sl=slice(i,i+b)
            result.extend(score(ops,i+1,seed,mu[sl],y[sl],variant(a[sl],m[sl])))
        print('Scored',seed,len(result))
    return result

@torch.no_grad()
def validate():
    ops=setup()
    nets=models()
    checks()
    data=cache('val')
    OUT.mkdir()
    write_json(OUT/'plan.json',dict(seeds=SEEDS,split='val',primary=.1,secondary=.2,
        full=FULL,high=HIGH,weights=digest(ROOT/'weights.json'),source=digest(Path(__file__)),tv_steps=320))
    result=evaluate(ops,data,nets)
    table(OUT/'val.csv',result)
    old={(int(r['case']),r['arm']):r for r in rows(DEST/'records.csv')+rows(DEST/'matched.csv')}
    for r in result:
        if r['seed']==SEEDS[0]:
            prev=old[r['case'],r['arm']]
            np.testing.assert_allclose([r[k] for k in KEYS[:6]],[float(prev[k]) for k in KEYS[:6]],atol=1e-5,rtol=1e-5)
    print('Original seed matched')
if __name__=='__main__':
    validate()
