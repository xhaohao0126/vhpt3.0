"""Single-pass student trained solely on frozen training-set teacher predictions."""
from alpha_holdout import verify,dataset,BASE
from alpha_follow import *
from train_paired import RUNS,state_hash
import time

ST=OUT/'student'
def load_student(seed):
    dest=ST/str(seed)
    cfg=read(dest/'done.json')
    assert cfg['hash']==digest(dest/'last.pt') and cfg['updates']==4000
    model=train.Step2UNet(16).to(DEVICE)
    model.load_state_dict(torch.load(dest/'last.pt',map_location=DEVICE,weights_only=True))
    return model.eval()

def fit(nets,x,seed):
    dest=ST/str(seed)
    if (dest/'done.json').exists():
        return load_student(seed)
    dest.mkdir()
    cfg=read(RUNS/f'A_{seed}/config.json')
    order=RUNS/f'order_{seed}.npy'
    assert digest(order)==cfg['order_sha256'] and cfg['lr']==.001
    train.set_seed(seed)
    net=train.Step2UNet(16).to(DEVICE)
    assert state_hash(net)==cfg['initial_sha256']
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=0.)
    with torch.no_grad():
        a,m=[torch.cat([nets[seed,key](z)[:,0] for z in x.split(4)]) for key in ('A','M50')]
        y=arms(a,m)['low_01'][:,None]
    assert y.shape==x.shape==(800,1,200,100)
    history=[]
    net.train()
    for epoch,idx in enumerate(torch.tensor(np.load(order),device=DEVICE),1):
        t=time.perf_counter()
        losses=[]
        for b in idx.split(4):
            opt.zero_grad(set_to_none=True)
            loss=(net(x[b])-y[b]).square().mean()
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        mse=float(torch.stack(losses).mean())
        assert np.isfinite(mse)
        history.append(dict(epoch=epoch,loss=mse,seconds=time.perf_counter()-t))
        table(dest/'training.csv',history)
        print(seed,epoch,mse,round(history[-1]['seconds'],2))
    assert epoch==20 and len(losses)==200
    torch.save(net.state_dict(),dest/'last.pt')
    write_json(dest/'done.json',dict(hash=digest(dest/'last.pt'),updates=4000,seed=seed,order=digest(order),
        initial=cfg['initial_sha256'],parameters=sum(p.numel() for p in net.parameters())))
    saved=load_student(seed)
    with torch.no_grad():
        torch.testing.assert_close(saved(x[:4]),net.eval()(x[:4]),atol=0,rtol=0)
    return saved

@torch.no_grad()
def score_students(ops,students):
    for split in ['val','ID','OOD']:
        data=cache('val') if split=='val' else dataset(split)
        mu,y,x=[data[k] for k in ('mu','sino_clean','sino_blur')]
        r=rows(OUT/(split+'.csv'))
        for seed,net in students.items():
            preds=torch.cat([net(z)[:,0] for z in x.split(4)])
            for i in range(0,len(x),40):
                sl=slice(i,i+40)
                r.extend(score(ops,i+1,seed,mu[sl],y[sl],dict(student=preds[sl])))
        table(OUT/('distill_'+split+'.csv'),r)
        print('Scored student',split)

def main():
    ops=setup()
    nets=models()
    lock=verify()
    assert all((OUT/(k+'.means.csv')).exists() for k in lock['counts'])
    if not ST.exists():
        ST.mkdir()
        write_json(ST/'protocol.json',dict(plan=lock['student'],lock=digest(BASE/'lock.json'),source=digest(Path(__file__))))
    assert read(ST/'protocol.json')['source']==digest(Path(__file__))
    x=cache('train')['sino_blur']
    students={s:fit(nets,x,s) for s in SEEDS}
    write_json(ST/'frozen.json',{str(s):digest(ST/str(s)/'last.pt') for s in SEEDS})
    score_students(ops,students)
if __name__=='__main__':
    main()
