"""Freeze before generating any new phantom, including downstream training choices."""
from alpha_follow import *
from generate_dataset import GeneratorConfig,generate_case
from generate_shift import sha
from mechanism import anchor
import sys

BASE=OUT/'holdout'
def prior_hashes():
    known=set()
    for file,key in (('experiments/qc/thesis_v1/cases.csv','mu_sha256'),(ROOT.parent/'sensitivity_v1/shifts/cases.csv','mu_hash')):
        known.update(v[key] for v in rows(Path(file)))
    for path in (ROOT/'holdout/protocol.json',ROOT.parent/'mechanism_v1/confirm/protocol.json'):
        known.update(v['mu'] for v in read(path)['cases'])
    assert len(known)==1550
    return known

def freeze():
    assert (OUT/'bands.means.csv').exists()
    known=prior_hashes()
    BASE.mkdir()
    paths=[ROOT/'weights.json',OUT/'plan.json',OUT/'masks.json',ROOT/'projection.mat',ROOT/'tv_config.mat']
    paths.extend(Path(__file__).with_name(name+'.py') for name in ['alpha_follow','alpha_holdout','alpha_validation','generate_dataset','alpha_stats','tv_transfer','mechanism'])
    write_json(BASE/'lock.json',dict(files={p.as_posix():digest(p) for p in paths},prior=len(known),
        seed=96314851,counts={'ID':100,'OOD':50},seeds=SEEDS,primary='low_01 vs fixed full_match TV SSIM per split',
        secondary='A M50 low_00 low_02 high_match old_combined, report paired FBP SSIM and all MSE',
        full=FULL,high=HIGH,low='1..16, keep M50 DC and high. alpha 0.1 primary and 0.2 secondary',
        tv='q=2 lambda=1e-4 320 iterations',statistics='mean over 3 seeds within case then 10000 paired bootstrap draws',
        student='per seed Step2UNet same A init and batches, 20 epochs AdamW lr .001 wd 0, MSE to low_01 on 800 train inputs only, last epoch, no selection',
        transfer='CGLS on same geometry 12 steps zero init no positivity, norm input then minmax output. All frozen including student. No tuning.'))
def verify():
    lock=read(BASE/'lock.json')
    for p,h in lock['files'].items():
        assert digest(Path(p))==h,p
    return lock

def generate():
    lock=verify()
    known=prior_hashes()
    cfg=GeneratorConfig(seed=lock['seed'])
    meta=[]
    for split,n in lock['counts'].items():
        arr=[]
        for i in range(1,n+1):
            u,y,x,info=generate_case('test_'+split,i,cfg,[])
            assert sha(u) not in known
            known.add(sha(u))
            meta.append(dict(split=split,case=i,seed=info['seed'],mu=sha(u),sino_clean=sha(y),sino_blur=sha(x)))
            arr.append([train.Step2MatDataset._normalize01(a) for a in (u,y,x)])
        np.savez(BASE/(split+'.npz'),**{k:np.stack(z)[:,None] for k,z in zip(('mu','sino_clean','sino_blur'),zip(*arr))})
    table(BASE/'cases.csv',meta)
    assert len(known)==1700
    write_json(BASE/'hashes.json',{p.name:digest(p) for p in BASE.iterdir()})
    print('Unique phantoms',len(known))

def dataset(split):
    verify()
    for name,h in read(BASE/'hashes.json').items():
        assert digest(BASE/name)==h
    with np.load(BASE/(split+'.npz')) as d:
        return {k:torch.tensor(d[k],device=DEVICE) for k in d.files}

def extended(tv,a,m):
    z=arms(a,m)
    z['old_combined']=anchor(tv,z['low_00']-(m-a).mean(1,keepdim=True),a,16)
    return z

@torch.no_grad()
def run():
    ops=setup()
    nets=models()
    for split in verify()['counts']:
        p=OUT/(split+'.csv')
        if p.exists():
            continue
        vals=evaluate(ops,dataset(split),nets,lambda a,m:extended(ops[-1],a,m))
        table(p,vals)

if __name__=='__main__':
    if 'freeze' in sys.argv:
        freeze()
        generate()
    run()
