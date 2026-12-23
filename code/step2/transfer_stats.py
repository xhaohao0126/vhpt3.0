"""Paired contrasts across projection, FBP and matched TV reconstructions."""
from pathlib import Path
import numpy as np
from summarize_sensitivity import read_csv, output, stats, SEEDS, plt

base = Path("experiments/results")
out = base/"transfer_v2"
raw = [r for file in sorted(out.glob("batch_*.csv")) for r in read_csv(file)]
fbp = read_csv(base/"confirmation_v1/fbp.csv")
tv = {(r["case"],r["arm"],int(r["seed"]),float(r["lam"]),int(r["step"])):r for r in raw}
orig = {(r["case"],r["arm"],int(r["seed"])):r for r in fbp}
assert len(tv)==len(raw)==10500 and len(orig)==2100
settings = sorted({key[-2:] for key in tv})
assert len(settings)==5
audit = read_csv(base/"confirmation_v1/tv.csv")
err = [abs(float(r["ssim"])-float(tv[r["case"],r["arm"],int(r["seed"]),.0001,80]["ssim"])) for r in audit]
print("Peak MATLAB SSIM difference",max(err))
assert max(err)<1e-4
contrasts,summary,links = [],[],[]
for group in ["all","new"]:
    for split in ["ID","OOD"]:
        cases = sorted({r["case"] for r in fbp if r["split"]==split and (group=="all" or r["tv"]=="False")})
        n = len(cases)
        assert n == (100 if split=="ID" else 50)-(10 if group=="new" else 0)
        ids = np.random.default_rng(13579).integers(0,n,(10000,n))
        for lam,k in settings:
            info = dict(group=group,split=split,n=n,lam=lam,step=k)
            vals = {}
            for arm in ["A","B","M50","S","R","C"]:
                seeds = SEEDS if arm not in ("R","C") else [0]
                def get(c,s):
                    t = tv[c,arm,s,lam,k]
                    f = orig[c,arm,s]
                    return [t["ssim"],t["psnr"],t["relative_step"],f["ssim"],f["sino_mse"]]
                v = np.array([[get(c,s) for s in seeds] for c in cases],float)
                assert np.isfinite(v).all()
                vals[arm] = v
                summary.append(dict(**info,arm=arm,ssim=v[:,:,0].mean(),psnr=v[:,:,1].mean(),
                                    median_step=np.median(v[:,:,2]),p95_step=np.percentile(v[:,:,2],95)))
            for arm in ["B","M50","S"]:
                d = vals[arm]-vals["A"]
                x = d.mean(1)
                t,f,m = x[:,0],x[:,3],x[:,4]
                contrasts.append(dict(**info,arm=arm,**stats(t,ids),delta_psnr=x[:,1].mean(),
                                      **dict(zip(map(str,SEEDS),d[:,:,0].mean(0)))))
                if lam==.0001 and k==320:
                    links.append(dict(**info,arm=arm,mse=m.mean(),fbp=f.mean(),tv=t.mean(),
                                      both=((f>0)&(t>0)).sum(),fbp_only=((f>0)&(t<=0)).sum(),
                                      tv_only=((f<=0)&(t>0)).sum(),neither=((f<=0)&(t<=0)).sum(),
                                      worse_sino_better_fbp=((m>0)&(f>0)).sum(),
                                      worse_sino_better_fbp_worse_tv=((m>0)&(f>0)&(t<0)).sum()))
output(out/"means.csv",summary)
output(out/"deltas.csv",contrasts)
output(out/"links.csv",links)
fig,axes = plt.subplots(1,2,figsize=(10,4.1),layout="constrained",sharey=True)
for ax,split in zip(axes,["ID","OOD"]):
    for arm,color,offset in zip(["B","M50","S"],["#7a8494","#bd512c","#006e74"],[-.15,0,.15]):
        selected = [r for r in contrasts if r["split"]==split and r["arm"]==arm and r["group"]=="all"]
        y = np.array([r["mean"] for r in selected])
        ax.errorbar(np.arange(5)+offset,y,yerr=[y-[r["low"] for r in selected],
                    [r["high"] for r in selected]-y],fmt="o",color=color,capsize=3,label=arm)
    ax.axhline(0,color="black",lw=.8)
    ax.set_xticks(range(5),[f"{a*1e4:g}\n{k}" for a,k in settings])
    ax.set_xlabel("Top: TV weight (× 10⁻⁴)     Bottom: iterations")
    ax.set_title(split)
axes[0].set_ylabel("TV SSIM difference vs A (95% interval)")
axes[0].legend()
fig.savefig(out/"robustness.png",dpi=150)
