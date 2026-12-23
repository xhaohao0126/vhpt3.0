"""Match solver scores by phantom, arm and training seed."""
from pathlib import Path
import numpy as np
import scipy.io as sio
from summarize_sensitivity import read_csv, output, SEEDS, stats, plt

ROOT = Path("experiments/results/confirmation_v1")
ARMS = ["R","C","A","B","M50","S"]
METRICS = ["ssim","psnr","sino_mse"]


def summarize():
    means, paired, directions = [], [], []
    for split, n in [("ID",100),("OOD",50)]:
        fbp = [r for r in read_csv(ROOT/"fbp.csv") if r["split"]==split]
        subsets = [("FBP",fbp,n)]
        if (ROOT/"tv.csv").exists():
            tv = [r for r in read_csv(ROOT/"tv.csv") if r["split"]==split]
            sub = [r for r in fbp if r["tv"]=="True"]
            subsets.extend([("FBP_sub",sub,10),("TV",tv,10)])
        for solver,rows,count in subsets:
            idx = {(r["case"],r["arm"],int(r["seed"])): [float(r[k]) for k in METRICS] for r in rows}
            cases = sorted({r["case"] for r in rows})
            assert len(cases)==count and len(rows)==len(idx)==14*count
            data = {}
            for arm in ARMS:
                seeds = [0] if arm in ["R","C"] else SEEDS
                v = np.array([[idx[c,arm,s] for s in seeds] for c in cases])
                assert np.isfinite(v).all()
                data[arm] = v
                for label,val in zip(["mean"]+seeds,[v.mean(axis=(0,1))]+list(v.mean(axis=0))):
                    means.append(dict(split=split,solver=solver,arm=arm,n=count,seed=label,
                                      **dict(zip(METRICS,val))))
            ids = np.random.default_rng(13579).integers(0,count,(10000,count))
            for a,b in [("M50","A"),("S","A"),("M50","S"),("M50","B"),("S","B")]:
                for j,metric in enumerate(METRICS):
                    d = (data[a]-data[b])[:,:,j]
                    paired.append(dict(split=split,solver=solver,delta=a+"-"+b,metric=metric,
                                       **stats(d.mean(axis=1),ids),**dict(zip(map(str,SEEDS),d.mean(axis=0)))))
            if solver=="FBP_sub":
                proxy, keys = data,cases
            if solver=="TV":
                assert cases==keys
                for arm in ARMS:
                    np.testing.assert_allclose(data[arm][:,:,2],proxy[arm][:,:,2],atol=1e-8)
                for arm in ["M50","S"]:
                    f = (proxy[arm]-proxy["A"])[:,:,0].mean(1)
                    t = (data[arm]-data["A"])[:,:,0].mean(1)
                    for case,x,y in zip(cases,f,t):
                        directions.append(dict(split=split,case=case,arm=arm,fbp=x,tv=y,same=x*y>0))
    output(ROOT/"means.csv",means)
    output(ROOT/"paired.csv",paired)
    if directions:
        output(ROOT/"transfer.csv",directions)
        figure()


def figure():
    fig,axes = plt.subplots(4,6,figsize=(12,8.6),layout="constrained")
    for i,split in enumerate(("ID","OOD")):
        file = sorted((ROOT/"tv_inputs").glob(split+"_*.mat"))[0]
        src = sio.loadmat(file)
        tv = sio.loadmat(ROOT/"tv_outputs"/file.name)["reconstruction"]
        for j,arr in enumerate([src["fbp"],tv.transpose(2,0,1)]):
            row = axes[2*i+j]
            for ax,img in zip(row,[src["mu"],arr[0],arr[2],arr[3],arr[4],arr[5]]):
                ax.imshow(img,cmap="gray")
                ax.set(xticks=[],yticks=[])
            row[0].set_ylabel(file.stem+"\n"+["FBP","TV"][j])
    for ax,name in zip(axes[0],["Phantom","Degraded","A","B","M50","S"]):
        ax.set_title(name)
    fig.suptitle("First selected case per split   |   Seed 20260622   |   Per-image normalization")
    fig.savefig(ROOT/"comparison.png",dpi=125)
    plt.close(fig)


if __name__=="__main__":
    summarize()
