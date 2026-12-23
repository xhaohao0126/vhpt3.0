"""A held-out solver. No tuning, labels only for scoring after reconstruction."""
from alpha_follow import *
from alpha_student import ST,load_student
from alpha_holdout import BASE,verify,extended,dataset
from scipy.io import loadmat
from scipy.sparse.linalg import LinearOperator,lsqr
from alpha_stats import analyze

def sq(z):
    return z.square().sum((1,2),keepdim=True)

def cgls(op,z):
    b=z/sq(z).sqrt()
    r=b
    s=op.adj(r)
    x=torch.zeros_like(s)
    p=s
    g=sq(s)
    for _ in range(12):
        q=op.forward(p)
        step=g/sq(q)
        x=x+step*p
        r=r-step*q
        s=op.adj(r)
        ng=sq(s)
        p=s+(ng/g)*p
        g=ng
    residual=sq(op.forward(x)-b).sqrt().flatten()
    assert torch.isfinite(x).all() and (residual<1).all()
    return x,residual

def numerical_check(op):
    # Check the recurrence independently of the float32 sparse GPU solver.
    mats=loadmat(ROOT/'projection.mat')
    p,r=mats['P'],mats['R']/op.scale
    def mv(u):
        return (r@(p@u).reshape(128,100,order='F')).ravel(order='F')
    def rmv(y):
        return p.T@(r.T@y.reshape(200,100,order='F')).ravel(order='F')
    mat=LinearOperator((20000,16384),matvec=mv,rmatvec=rmv,dtype=np.float64)
    rng=np.random.default_rng(92)
    z=rng.normal(size=16384)
    b=mv(z)
    b=b/np.linalg.norm(b)
    truth=lsqr(mat,b,iter_lim=12,atol=0,btol=0,conlim=0)[0]
    class Double:
        def forward(self,u):
            return torch.tensor(mv(u.numpy().ravel())).view(1,200,100)
        def adj(self,v):
            return torch.tensor(rmv(v.numpy().ravel())).view(1,128,128)
    ref,_=cgls(Double(),torch.tensor(b).view(1,200,100))
    err=np.linalg.norm(ref.numpy().ravel()-truth)/np.linalg.norm(truth)
    assert err<1e-5,err
    x=torch.tensor(z.reshape(128,128,order='F'),device=DEVICE,dtype=torch.float32)[None]
    y=torch.tensor(b.reshape(200,100,order='F'),device=DEVICE,dtype=torch.float32)[None]
    np.testing.assert_allclose(op.forward(x)[0].cpu(),mv(z).reshape(200,100,order='F'),atol=1e-5)
    np.testing.assert_allclose(op.adj(y)[0].cpu(),rmv(b).reshape(128,128,order='F'),atol=1e-6)
    return float(err)

@torch.no_grad()
def run():
    lock=verify()
    frozen=read(ST/'frozen.json')
    ops=setup()
    k,op=ops[1:]
    nets=models()
    for s in SEEDS:
        assert digest(ST/str(s)/'last.pt')==frozen[str(s)]
        nets[s,'student']=load_student(s)
    check=numerical_check(op)
    protocol=dict(method=lock['transfer'],source=digest(Path(__file__)),weights=frozen,
                  lock=digest(BASE/'lock.json'),lsqr_relative_double_error=check)
    protocol['input_max_diff']={}
    for split in lock['counts']:
        old={(int(r['case']),int(r['seed']),r['arm']):float(r['sino_mse']) for r in rows(OUT/('distill_'+split+'.csv'))}
        d=dataset(split)
        x,y,mu=[d[k] for k in ('sino_blur','sino_clean','mu')]
        results=[]
        for seed in SEEDS:
            a,m=[torch.cat([nets[seed,name](v)[:,0] for v in x.split(4)]) for name in ('A','M50')]
            # Student scoring inherited deterministic cuDNN from train.set_seed.
            with torch.backends.cudnn.flags(enabled=True,benchmark=False,deterministic=True,allow_tf32=torch.backends.cudnn.allow_tf32):
                st=torch.cat([nets[seed,'student'](v)[:,0] for v in x.split(4)])
            blocks=[extended(op,aa,mm) for aa,mm in zip(a.split(6),m.split(6))]
            preds={key:torch.cat([p[key] for p in blocks]) for key in blocks[0]}
            preds['student']=st
            for name,z in preds.items():
                err=max(abs(float(e)-old[i,seed,name]) for i,e in enumerate((z[:,None]-y).square().mean((1,2,3)).cpu(),1))
                protocol['input_max_diff'][f'{split}_{seed}_{name}']=err
                print(split,seed,name,err)
                assert err<1e-7,err
                pred,resid=zip(*[cgls(op,v) for v in z.split(32)])
                w=norm(torch.cat(pred)[:,None])
                scores=torch.stack([(w-mu).square().mean((1,2,3)),ssim(w,mu,k),torch.cat(resid),
                                    (z[:,None]-y).square().mean((1,2,3))],1).cpu().numpy()
                for i,(mse,ss,res,sm) in enumerate(scores,1):
                    assert abs(sm-old[i,seed,name])<1e-7
                    results.append(dict(case=i,seed=seed,arm=name,cgls_mse=float(mse),cgls_ssim=float(ss),residual=float(res)))
        assert len(results)==len(old)
        path=OUT/('cgls_'+split+'.csv')
        table(path,results)
        print(split)
        analyze(path)
    write_json(OUT/'transfer_checked.json',protocol)

if __name__=='__main__':
    run()
