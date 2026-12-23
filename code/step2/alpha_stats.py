"""Aggregate seed pairs within each phantom before paired bootstrap."""
from pathlib import Path
import csv
import numpy as np
import sys
base=Path("experiments/results/alpha_follow_v1")
def save(file,rows):
    with file.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def analyze(path):
    with path.open() as f:
        r=list(csv.DictReader(f))
    seeds=sorted(set(v["seed"] for v in r))
    cases=sorted(set(int(v["case"]) for v in r))
    arms=list(dict.fromkeys(v["arm"] for v in r))
    keys=list(r[0])[3:]
    idx={(v['seed'],int(v['case']),v['arm']):[float(v[k]) for k in keys] for v in r}
    assert len(idx)==len(r)==len(seeds)*len(cases)*len(arms)
    a={name:np.array([[idx[s,i,name] for i in cases] for s in seeds]) for name in arms}
    assert all(np.isfinite(v).all() for v in a.values())
    means=[]
    ids=np.random.default_rng(3431).integers(0,len(cases),(10000,len(cases)))
    for j,s in enumerate(seeds+['mean']):
        val={name:(v.mean(0) if s=='mean' else v[j]).mean(0) for name,v in a.items()}
        for name,x in val.items():
            row=dict(seed=s,arm=name,**dict(zip(keys,x)))
            if 'A' in a:
                for key,first,last,out in [('fbp_ssim','A','M50','fbp_retained'),('tv_ssim','M50','A','tv_recovered')]:
                    if key not in keys:continue
                    k=keys.index(key)
                    denom=val[last][k]-val[first][k]
                    row[out]=(x[k]-val[first][k])/denom if denom>0 else ''
            means.append(row)
            if (s=='mean' or name=='low_01') and not name.startswith('random_'):
                print(s,name,*[round(q,6) if q!='' else 'NA' for q in list(row.values())[2:]])
    diffs=[]
    comparisons=[('low_01',k) for k in arms if k!='low_01'] if 'low_01' in a else [('low','mid'),('low','random'),('raw_low','raw_mid'),('low','base')]
    if 'student' in a: comparisons += [('student',k) for k in ['A','M50','low_01']]
    for u,v in comparisons:
        for k,key in enumerate(keys):
            d=(a[u][:,:,k]-a[v][:,:,k]).mean(0)
            lo,hi=np.quantile(d[ids].mean(1),[.025,.975])
            diffs.append(dict(target=u,reference=v,metric=key,diff=d.mean(),lo=lo,hi=hi,positive=int((d>0).sum()),n=len(cases)))
    save(path.with_suffix('.means.csv'),means)
    save(path.with_suffix('.pairs.csv'),diffs)
if __name__=='__main__':
    for name in sys.argv[1:]:
        print(name)
        analyze(base/(name+'.csv'))
