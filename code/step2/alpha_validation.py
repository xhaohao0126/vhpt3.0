"""Stage C1. Fixed validation-only sweep of non-DC detector coefficients."""
import csv
from pathlib import Path
import numpy as np
import scipy.io as sio
import torch
from train_sensitivity import SEED, verified_model, OUT, location, read, digest, cache
from calibrate_fbp import QC, DATA, train, table, write_json, sources
from tv_transfer import TV, ROOT, DEVICE, norm, ssim

DEST = ROOT.parent/"alpha_val_v1"
ALPHAS = list(range(11))
SAMPLE = ["A","M50","low_00","low_05","high_05","full_05","reverse_10"]


def decompose(d):
    spectrum = torch.fft.rfft(d,dim=1)
    mask = torch.zeros_like(spectrum)
    mask[:,1:17] = 1
    low = torch.fft.irfft(spectrum*mask,n=200,dim=1)
    dc = d.mean(1,keepdim=True)
    return low,d-dc-low,dc


def variants(a,m):
    low,high,dc = decompose(m-a)
    out = {"A":a, "M50":m}
    for i in ALPHAS:
        t = i/10
        out[f"low_{i:02d}"] = m-(1-t)*low
        out[f"full_{i:02d}"] = a+t*(m-a)
        out[f"high_{i:02d}"] = m-(1-t)*high
        out[f"reverse_{i:02d}"] = a+t*low
    for i in (-2,12):
        out[f"probe_{i}"] = m-(1-i/10)*low
    out["old_low16"] = m-low-dc
    l,h = [v.norm(dim=(1,2),keepdim=True) for v in (low,high)]
    size = torch.minimum(l,h)
    assert (size>0).all()
    out["eq_low"] = m-low*(size/l)
    out["eq_high"] = m-high*(size/h)
    torch.testing.assert_close(out["low_00"]+out["reverse_10"],a+m)
    torch.testing.assert_close(out["low_00"].mean(1),m.mean(1))
    torch.testing.assert_close(out["full_10"],m)
    torch.testing.assert_close((m-out["eq_low"]).norm(dim=(1,2)),(m-out["eq_high"]).norm(dim=(1,2)))
    return out


def checks():
    audit=read(QC/"audit.json")
    assert audit["sources"]==sources() and digest(QC/"cases.csv")==audit["cases"]
    assert digest(DATA/"manifest.json")==audit["manifest"]
    with (QC/"cases.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r["split"]=="val"]
    ds=train.Step2MatDataset(DATA/"val")
    assert len(rows)==len(ds)==100
    for r,p in zip(rows,ds.case_paths):
        assert Path(r["path"])==p and digest(p)==r["sha256"]
    return rows


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    rows=checks()
    ref=read(location(OUT,"A")/"config.json")
    nets={k:verified_model(OUT,k,ref) for k in ("A","M50")}
    val=cache("val")
    a,m=[torch.cat([net(t)[:,0] for t in val["sino_blur"].split(4)]) for net in nets.values()]
    y,mu=val["sino_clean"][:,0],val["mu"]
    with (ROOT.parent/"mechanism_v1/explore/val.csv").open() as f:
        old={(r["arm"],int(r["case"])):r for r in csv.DictReader(f)}
    for name,z in zip(nets,[a,m]):
        np.testing.assert_allclose((z-y).square().mean((1,2)).cpu(),[float(old[name,i+1]["mse"]) for i in range(100)],rtol=.0001,atol=1e-8)
    print("100 validation cases verified. Both archived prediction MSEs matched.")
    DEST.mkdir()
    table(DEST/"manifest.csv",rows)
    np.savez(DEST/"paired.npz",A=a.cpu().numpy(),M50=m.cpu().numpy())
    write_json(DEST/"protocol.json",dict(split="val",seed=SEED,mask="1:16 inclusive, detector rFFT",alpha=[i/10 for i in ALPHAS],
          tv_lambda=.0001,tv_steps=320,primary="maximize TV SSIM recovery on validation",reference="FBP retention >= .50 separately",
          script=digest(Path(__file__)), predictions=digest(DEST/"paired.npz"),
          weights={k:digest(location(OUT,k)/"last_model.pt") for k in nets}))
    tv=TV()
    op=train.DifferentiableFBP().to(DEVICE)
    kernel=train.SSIMLoss().kernel.to(DEVICE)
    all_rows=[]
    for i in range(100):
        z=variants(a[i:i+1],m[i:i+1])
        x=torch.cat(list(z.values()))
        target=mu[i:i+1].expand(len(x),-1,-1,-1)
        fbp=norm(op(x[:,None]))
        _,u,move=next(tv.solve(x,[320]))
        image=norm(u[:,None])
        if i==0:
            idx=[list(z).index(k) for k in SAMPLE]
            sio.savemat(DEST/"check.mat",dict(sino=x[idx].cpu().numpy(),gpu=u[idx].cpu().numpy(),labels=SAMPLE,mu=target[0,0].cpu().numpy()))
        values=torch.stack([(x-y[i]).square().mean((1,2)),ssim(x[:,None],y[i:i+1,None].expand_as(x[:,None]),kernel),
               (fbp-target).square().mean((1,2,3)),ssim(fbp,target,kernel),
               (image-target).square().mean((1,2,3)),ssim(image,target,kernel),
               (x-m[i]).norm(dim=(1,2)),move,((x<0)|(x>1)).float().mean((1,2))],1).cpu().numpy()
        keys=["sino_mse","sino_ssim","fbp_mse","fbp_ssim","tv_mse","tv_ssim","change","relative_step","outside"]
        assert np.isfinite(values).all()
        for name,row in zip(z,values):
            all_rows.append(dict(case=i+1,arm=name,**dict(zip(keys,map(float,row)))))
            if name in nets:
                for j,k in [(3,"fbp"),(5,"tv")]:
                    assert abs(row[j]-float(old[name,i+1][k]))<1e-4,(i,name,k,row[j],old[name,i+1][k])
        if (i+1)%10==0:
            print("Verified",i+1,"cases")
    table(DEST/"records.csv",all_rows)
    print("Scored",len(all_rows))


if __name__=="__main__":
    main()
