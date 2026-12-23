"""Match validation FBP SSIM without using the TV score of the control to tune it."""
import csv
import torch
import numpy as np
import scipy.io as sio
from alpha_validation import DEST, DEVICE, norm, ssim, TV, cache, train, table, decompose, read, digest

@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    assert digest(DEST/"paired.npz")==read(DEST/"protocol.json")["predictions"]
    with (DEST/"records.csv").open() as f:
        rows=list(csv.DictReader(f))
    def mean(name,k):
        return np.mean([float(r[k]) for r in rows if r["arm"]==name])
    best=max([f"low_{i:02d}" for i in range(11)],key=lambda a:mean(a,"tv_ssim"))
    target=mean(best,"fbp_ssim")
    pair=np.load(DEST/"paired.npz")
    a,m=(torch.tensor(pair[key],device=DEVICE) for key in ("A","M50"))
    low,high,dc=decompose(m-a)
    val=cache("val")
    y,mu=val["sino_clean"],val["mu"]
    op=train.DifferentiableFBP().to(DEVICE)
    kernel=train.SSIMLoss().kernel.to(DEVICE)
    tv=TV()
    def calc(z):
        f=norm(torch.cat([op(b[:,None]) for b in z.split(10)]))
        return f,ssim(f,mu,kernel)
    results=[]
    for name,change in [("full_match",m-a),("high_match",high)]:
        lo,hi=0.,1.
        assert calc(m-change)[1].mean()<=target<=calc(m)[1].mean()
        for _ in range(19):
            t=(lo+hi)/2
            z=m-(1-t)*change
            f,s=calc(z)
            if s.mean()<target:
                lo=t
            else:
                hi=t
        assert abs(float(s.mean())-target)<1e-6
        u=torch.cat([next(tv.solve(b,[320]))[1] for b in z.split(25)])
        image=norm(u[:,None])
        vals=torch.stack([(z[:,None]-y).square().mean((1,2,3)),ssim(z[:,None],y,kernel),
                             (f-mu).square().mean((1,2,3)),s,(image-mu).square().mean((1,2,3)),
                             ssim(image,mu,kernel)],1).cpu().numpy()
        keys=["sino_mse","sino_ssim","fbp_mse","fbp_ssim","tv_mse","tv_ssim"]
        for j,v in enumerate(vals):
            results.append(dict(case=j+1,arm=name,alpha=t,**dict(zip(keys,map(float,v)))))
        print(name,t,vals.mean(0))
    table(DEST/"matched.csv",results)
    idx=[0,24,49,74,99]
    cand=m-(1-int(best[-2:])/10)*low
    u=next(tv.solve(cand[idx],[320]))[1]
    sio.savemat(DEST/"selected.mat",dict(sino=cand[idx].cpu().numpy(),gpu=u.cpu().numpy(),
                labels=[f"val_{i+1:03d}" for i in idx],mu=mu[idx,0].cpu().numpy()))

if __name__=="__main__":
    main()
