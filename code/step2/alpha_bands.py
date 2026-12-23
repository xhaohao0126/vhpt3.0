"""Control bandwidth and perturbation norm from a shared DC-corrected baseline."""
from alpha_follow import *
from pathlib import Path
rng=np.random.default_rng(464281)
masks={'low':list(range(1,17)),'mid':list(range(17,33))}
for i in range(8):
    masks[f'random_{i}']=sorted(rng.choice(np.arange(1,100),16,replace=False).tolist())

def variants(a,m):
    d=m-a
    base=m-d.mean(1,keepdim=True)
    f=torch.fft.rfft(d,dim=1)
    parts={}
    for name,idx in masks.items():
        mask=torch.zeros_like(f)
        mask[:,idx]=1
        parts[name]=torch.fft.irfft(f*mask,n=200,dim=1)
    sizes={k:v.norm(dim=(1,2),keepdim=True) for k,v in parts.items()}
    size=torch.stack(list(sizes.values())).amin(0)
    assert (size>0).all()
    out=dict(base=base,raw_low=base-parts['low'],raw_mid=base-parts['mid'])
    for k,v in parts.items():
        out[k]=base-v*(size/sizes[k])
        torch.testing.assert_close((out[k]-base).norm(dim=(1,2),keepdim=True),size,atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(out[k].mean(1),a.mean(1))
    return out

@torch.no_grad()
def run():
    ops=setup()
    checks()
    nets=models()
    assert not (OUT/'masks.json').exists()
    write_json(OUT/'masks.json',dict(script=digest(Path(__file__)),masks=masks,
        baseline='M50 with DC from A',scale='minimum norm of all 10 changes per case and seed',
        primary='low vs mid TV SSIM',secondary='low vs mean over 8 random masks'))
    r=evaluate(ops,cache('val'),nets,variants,4)
    groups={}
    for row in r:
        if row['arm'].startswith('random_'):
            groups.setdefault((row['case'],row['seed']),[]).append(row)
    for (i,s),g in groups.items():
        assert len(g)==8
        r.append(dict(case=i,seed=s,arm='random',**{k:np.mean([v[k] for v in g]) for k in KEYS}))
    table(OUT/'bands.csv',r)
if __name__=='__main__':
    run()
