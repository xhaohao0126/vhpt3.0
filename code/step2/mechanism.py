"""Cross-solver interventions with frozen models. No labels for fusion."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from calibrate_fbp import digest, table, train, write_json
from confirm_candidates import models, SEEDS, ROOT
from evaluate_sensitivity import norm, ssim
from generate_dataset import GeneratorConfig, generate_case
from generate_shift import sha
from train_paired import cache
from tv_transfer import TV, DEVICE, read, item

BASE = ROOT.parent / "mechanism_v1"


def replace_low(m, a, cutoff):
    delta = torch.fft.rfft(a-m,dim=1)
    delta[:,cutoff+1:] = 0
    return m + torch.fft.irfft(delta,n=m.shape[1],dim=1)


def anchor(tv, m, a, steps):
    # Gradient descent on ||P^T(z-a)||^2/2 with normalized P.
    z = m
    for _ in range(steps):
        z = z - tv.forward(tv.adj(z-a))
    return z


def bands(e):
    f = torch.fft.rfft(e,dim=1,norm="ortho").abs().square()
    f[:,1:-1] *= 2
    power = torch.stack([f[:,i:j].sum((1,2)) for i,j in ((0,1),(1,4),(4,16),(16,101))],1)/20000
    torch.testing.assert_close(power.sum(1), e.square().mean((1,2)), rtol=1e-4,atol=1e-8)
    return power


def transform(tv, preds, phase):
    a,m = preds["A"],preds["M50"]
    if phase=="explore":
        for k in (0,1,3,8,16):
            preds["low"+str(k)] = replace_low(m,a,k)
        for k in (4,16,64):
            preds["proj"+str(k)] = anchor(tv,m,a,k)
        preds["mean"] = (m+a)/2
    else:
        preds["mean"] = (m+a)/2
        preds["dc"] = replace_low(m,a,0)
        preds["low16"] = replace_low(m,a,16)
        preds["reverse"] = replace_low(a,m,16)
        preds["proj16"] = anchor(tv,m,a,16)
        preds["proj64"] = anchor(tv,m,a,64)
        preds["combined"] = anchor(tv,preds["low16"],a,16)
    return preds


def score(tv, fbp, kernel, z, ref, y):
    im = fbp(z[:,None])
    _,recon,_ = next(tv.solve(z,[320]))
    r = norm(recon[:,None])
    residual = tv.forward(recon)-z/z.norm(dim=(1,2),keepdim=True)
    e = z-y
    stats = dict(mse=e.square().mean((1,2)),fbp=ssim(im,ref,kernel),tv=ssim(r,ref,kernel),
                 reproj=residual.flatten(1).norm(dim=1),adj=tv.adj(e).flatten(1).norm(dim=1),
                 outside=((z<0)|(z>1)).float().mean((1,2)))
    stats.update(zip(["dc","k1_3","k4_15","k16_100"],bands(e).T))
    arr = torch.stack(list(stats.values()),1).cpu().numpy()
    assert np.isfinite(arr).all()
    return [dict(zip(stats,map(float,v))) for v in arr]


@torch.no_grad()
def run(phase):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    base = BASE/phase
    base.mkdir(parents=True,exist_ok=False)
    nets = models()
    tv = TV()
    fbp = train.DifferentiableFBP().to(DEVICE)
    kernel = train.SSIMLoss().kernel.to(DEVICE)
    for split, data in datasets(phase):
        rows = []
        for i in range(0,len(data),4):
            block = data[i:i+4]
            ref,y,x = [torch.tensor(np.stack(t),device=DEVICE) for t in zip(*block)]
            for seed in SEEDS[:1] if phase=="explore" else SEEDS:
                preds = {a:nets[seed,a](x[:,None])[:,0] for a in ("A","M50","S")}
                preds = transform(tv,preds,phase)
                if phase=="confirm":
                    torch.testing.assert_close(preds["reverse"]+preds["low16"],
                                               preds["A"]+preds["M50"],atol=1e-6,rtol=1e-6)
                    before = tv.adj(preds["low16"]-preds["A"]).flatten(1).norm(dim=1)
                    after = tv.adj(preds["combined"]-preds["A"]).flatten(1).norm(dim=1)
                    assert (after<=before+1e-5).all()
                vals = score(tv,fbp,kernel,torch.cat(list(preds.values())),
                             ref[:,None].repeat(len(preds),1,1,1), y.repeat(len(preds),1,1))
                for j,v in enumerate(vals):
                    rows.append(dict(split=split,case=i+j%len(block)+1,seed=seed,
                                     arm=list(preds)[j//len(block)],**v))
            if (i+len(block))%20==0:
                print(split,i+len(block))
        table(base/(split+".csv"),rows)
        for name in preds:
            arr = [v for v in rows if v["arm"]==name]
            print(split,name,*[round(np.mean([r[k] for r in arr]),6) for k in ("mse","fbp","tv","reproj","adj")])


def datasets(phase):
    if phase=="explore":
        val = cache("val")
        yield "val", list(zip(*(val[k][:,0].cpu().numpy() for k in ("mu","sino_clean","sino_blur"))))
    elif phase=="confirm":
        prior = set()
        for file,key in (("experiments/qc/thesis_v1/cases.csv","mu_sha256"),
                         ("experiments/results/sensitivity_v1/shifts/cases.csv","mu_hash")):
            with open(file) as f:
                prior.update(r[key] for r in csv.DictReader(f))
        prior.update(r["mu"] for r in read(ROOT/"holdout/protocol.json")["cases"])
        assert len(prior)==1400
        cfg = GeneratorConfig(seed=83219021)
        manifest,sets = [],{}
        for split,n in (("ID",100),("OOD",50)):
            sets[split] = []
            for i in range(1,n+1):
                mu,y,x,info = generate_case("test_"+split,i,cfg,[])
                assert sha(mu) not in prior
                prior.add(sha(mu))
                sets[split].append((mu,y,x))
                manifest.append(dict(split=split,case=i,seed=info["seed"],mu=sha(mu),clean=sha(y),input=sha(x)))
        write_json(BASE/phase/"protocol.json",dict(script=digest(Path(__file__)),seed=cfg.seed,
            weights=digest(ROOT/"weights.json"),tv_iterations=320,lambda_tv=0.0001,
            method="combined",control="M50",secondary=["A","mean","low16","proj16","proj64","S"],
            outcomes=["fbp","tv","mse"],cases=manifest))
        yield from sets.items()
    else:
        raise ValueError(phase)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase")
    run(parser.parse_args().phase)
