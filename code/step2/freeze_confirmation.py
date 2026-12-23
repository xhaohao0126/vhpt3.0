"""Freeze fresh holdouts, TV sample IDs and an exact rotate/sum operator."""
import csv
import json
from pathlib import Path
import numpy as np
import scipy.io as sio
from scipy import sparse, special
from generate_dataset import GeneratorConfig, generate_case, normalize01, radon_like_transform
from generate_shift import sha
import cv2

BASE = Path("experiments/results/confirmation_v1")
DATA = BASE / "holdout"


def projection():
    # Same inverse coordinate map and constant boundary as ndimage.rotate.
    r,c = np.indices((128,128), dtype=float).reshape(2,-1) - 63.5
    blocks = []
    for angle in np.arange(100)*1.8:
        ca, sa = special.cosdg(angle), special.sindg(angle)
        y, x = ca*r+sa*c+63.5, -sa*r+ca*c+63.5
        valid = (x>=0)&(x<=127)&(y>=0)&(y<=127)
        y,x = y[valid],x[valid]
        ix,iy = np.floor(x).astype(int),np.floor(y).astype(int)
        cols, weights = [], []
        for dx in (0,1):
            for dy in (0,1):
                cols.append(np.minimum(ix+dx,127)*128+np.minimum(iy+dy,127))
                weights.append((1-abs(x-ix-dx))*(1-abs(y-iy-dy)))
        block = sparse.csr_matrix((np.concatenate(weights),
                  (np.tile((c[valid]+63.5).astype(int),4),np.concatenate(cols))),shape=(128,16384))
        block.eliminate_zeros()
        blocks.append(block)
    p = sparse.vstack(blocks, format="csc")
    resize = cv2.resize(np.eye(128,dtype=np.float32),(128,200),interpolation=cv2.INTER_CUBIC)
    return p,resize.astype(float)


def main():
    DATA.mkdir(exist_ok=False)
    used = set()
    for file,key in (("qc/thesis_v1/cases.csv","mu_sha256"),
                     ("results/sensitivity_v1/shifts/cases.csv","mu_hash")):
        with (Path("experiments")/file).open() as f:
            used.update(r[key] for r in csv.DictReader(f))
    assert len(used)==1250
    cfg = GeneratorConfig(seed=72104133)
    rng = np.random.default_rng(13579)
    rows = []
    for group,n in [("ID",100),("OOD",50)]:
        pick = set(rng.choice(n,10,replace=False))
        for i in range(n):
            mu,y,x,meta = generate_case("test_"+group,i+1,cfg,[])
            assert sha(mu) not in used
            used.add(sha(mu))
            name = f"{group}_{i+1:03d}"
            np.savez(DATA / f"{name}.npz",mu=mu,sino_clean=y,sino_blur=x)
            rows.append(dict(case=name,split=group,tv=i in pick,seed=meta["seed"],
                             mu=sha(mu),sino_clean=sha(y),sino_blur=sha(x)))
    protocol = dict(previous=1250, generator_seed=cfg.seed, selection_seed=13579,
                    primary="M50 and S versus A, paired SSIM within split",
                    secondary=["B","M50 versus S","PSNR","sinogram MSE"],
                    bootstrap=10000, cases=rows)
    (DATA / "protocol.json").write_text(json.dumps(protocol,indent=2))
    print("Frozen", len(rows), [r["case"] for r in rows if r["tv"]])
    p,resize = projection()
    val = sio.loadmat("output/phase1_dataset/val/case_001/case_001.mat")
    mu = val["mu"]
    raw = resize @ (p @ mu.ravel(order="F")).reshape(128,100,order="F")
    err = np.max(np.abs(normalize01(raw)-val["sino_clean"]))
    print("Forward check",err,p.nnz)
    assert err < 1e-4
    sio.savemat(BASE/"projection.mat",dict(P=p, R=resize,mu=mu,clean=val["sino_clean"],
                blur=val["sino_blur"],maxerr=err))


if __name__=="__main__":
    main()
