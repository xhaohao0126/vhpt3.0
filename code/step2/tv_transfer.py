"""Batched q=2 port of Step3 tomo_tv, using confirm_tv's synthetic operator."""
from pathlib import Path
import time
import numpy as np
import scipy.io as sio
import torch
from torch.nn import functional as F

from score_confirmation import ROOT, KEYS, item, read, models, train, DEVICE, ev, table, write_json
from evaluate_sensitivity import norm, ssim

OUT = ROOT.parent / "transfer_v2"
LAMBDA = 1e-4


class TV:
    def __init__(self):
        d = sio.loadmat(ROOT/"projection.mat")
        self.scale = float(sio.loadmat(ROOT/"tv_config.mat")["scale"].item())
        def csr(m):
            a = m.tocsr()
            return torch.sparse_csr_tensor(a.indptr, a.indices, a.data.astype(np.float32),
                                           size=a.shape,device=DEVICE)
        self.p = csr(d["P"])
        self.pt = csr(d["P"].T)
        self.r = torch.tensor(d["R"],device=DEVICE,dtype=torch.float32)/self.scale

    def forward(self, u):
        proj = self.p @ u.transpose(-1,-2).flatten(1).T.contiguous()
        return (proj.T.reshape(-1,100,128) @ self.r.T).transpose(1,2)

    def adj(self, w):
        a = (w.transpose(1,2) @ self.r).flatten(1).T.contiguous()
        return (self.pt @ a).T.reshape(-1,128,128).transpose(1,2).contiguous()

    def solve(self, x, steps, lam=LAMBDA):
        m = x / x.norm(dim=(1,2),keepdim=True)
        v = torch.zeros_like(m)
        u = torch.zeros(len(m),128,128,device=DEVICE)
        lead = px = py = u
        step = 8**-.5
        for i in range(1,max(steps)+1):
            v = (v + step*(self.forward(u)-m))/(1+step)
            px = px + step*F.pad(lead[:,:,1:]-lead[:,:,:-1],(0,1))
            py = py + step*F.pad(lead[:,1:]-lead[:,:-1],(0,0,0,1))
            den = ((px.square()+py.square()).sqrt()/lam).clamp_min(1)
            px, py = px/den, py/den
            div = px - F.pad(px[:,:,:-1],(1,0)) + py - F.pad(py[:,:-1],(0,0,1,0))
            prev = u
            u = (prev - step*(self.adj(v)-div)).clamp_min(0)
            lead = 2*u-prev
            if i in steps:
                move = (u-prev).flatten(1).norm(dim=1)/u.flatten(1).norm(dim=1)
                yield i,u,move


def parity(tv, rows):
    checks = []
    for r in rows:
        if not r["tv"]:
            continue
        f = r["case"]+".mat"
        x = sio.loadmat(ROOT/"tv_inputs"/f)["deblurred_sinogram"]
        y = sio.loadmat(ROOT/"tv_outputs"/f)["reconstruction"]
        x = torch.tensor(x.transpose(2,0,1),device=DEVICE).contiguous()
        _,u,_ = next(tv.solve(x,[80]))
        ref = y.transpose(2,0,1)
        err = np.linalg.norm((u.cpu().numpy()-ref).reshape(14,-1),axis=1)/np.linalg.norm(ref.reshape(14,-1),axis=1)
        assert err.max()<1e-4,err.max()
        for key,e in zip(KEYS,err):
            checks.append(dict(case=r["case"],seed=key[0],arm=key[1],rel_error=e))
    assert len(checks)==280
    table(OUT/"matlab_parity.csv",checks)
    print("Max relative error",max(r["rel_error"] for r in checks))


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    tv = TV()
    rows = read(ROOT/"holdout/protocol.json")["cases"]
    start = time.monotonic()
    parity(tv, rows)
    print("Parity seconds",time.monotonic()-start)
    nets = models()
    op = train.DifferentiableFBP().to(DEVICE)
    kernel = train.SSIMLoss().kernel.to(DEVICE)
    records = []
    for offset in range(0,len(rows),4):
        group = rows[offset:offset+4]
        dest = OUT / f"batch_{offset:03d}.csv"
        if dest.exists():
            continue
        mu,y,x = [torch.tensor(np.stack(a),device=DEVICE) for a in zip(*(item(r) for r in group))]
        predictions = [x,y]+[nets[key](x[:,None])[:,0] for key in KEYS[2:]]
        z = torch.stack(predictions,dim=1).flatten(0,1)
        ref = mu.repeat_interleave(14,0)[:,None]
        meta = [dict(case=r["case"],split=r["split"],pilot=r["tv"],seed=s,arm=a)
                for r in group for s,a in KEYS]
        block = []
        def save(lam,k,u,move):
            recon = norm(u[:,None])
            scores = torch.stack([ssim(recon,ref,kernel),
                -10*(recon-ref).square().mean((1,2,3)).log10(),move],1).cpu().numpy()
            assert np.isfinite(scores).all()
            for info,(s,p,t) in zip(meta,scores):
                block.append(dict(**info,lam=lam,step=k,ssim=float(s),psnr=float(p),relative_step=float(t)))
        for lam,steps in [(LAMBDA,[80,160,320]),(5e-5,[160]),(2e-4,[160])]:
            for k,u,move in tv.solve(z,steps,lam):
                save(lam,k,u,move)
        assert len(block)==70*len(group)
        table(dest,block)
        print("Cases",offset+len(group),"seconds",round(time.monotonic()-start,1))


if __name__=="__main__":
    main()
