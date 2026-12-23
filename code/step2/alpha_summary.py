"""Case-level diagnostics for the validation-only alpha experiment."""
import numpy as np
from pathlib import Path
from summarize_sensitivity import read_csv, output, plt, stats
from scipy.io import loadmat
from hashlib import sha256
import json

base=Path("experiments/results/alpha_val_v1")
rows=read_csv(base/"records.csv")+read_csv(base/"matched.csv")
keys=["sino_mse","sino_ssim","fbp_mse","fbp_ssim","tv_mse","tv_ssim"]
idx={(r["arm"],int(r["case"])):r for r in rows}
assert len(idx)==len(rows)==5300
v={name:np.array([[idx[name,i][k] for k in keys] for i in range(1,101)],float)
    for name in dict.fromkeys(r["arm"] for r in rows)}
assert all(np.isfinite(x).all() for x in v.values())
for name,ref in [("low_10","M50"),("full_00","A"),("reverse_00","A"),("high_10","M50")]:
    np.testing.assert_allclose(v[name],v[ref],atol=.00001)
np.testing.assert_allclose([float(idx["eq_low",i]["change"]) for i in range(1,101)],
                           [float(idx["eq_high",i]["change"]) for i in range(1,101)],rtol=1e-5)
ids=np.random.default_rng(2041).integers(0,100,(10000,100))
def rates(x,a,m):
    return (x[...,5]-m[...,5])/(a[...,5]-m[...,5]), (x[...,3]-a[...,3])/(m[...,3]-a[...,3])
means={k:x.mean(0) for k,x in v.items()}
boot={k:v[k][ids].mean(1) for k in ("A","M50")}
results={}
for k,x in v.items():
    r,f=rates(means[k],means["A"],means["M50"])
    br,bf=rates(x[ids].mean(1),boot["A"],boot["M50"])
    alpha=float(idx[k,1]["alpha"]) if k.endswith("match") else int(k.split("_")[1])/10 if k.startswith(("low_","full_","high_","reverse_","probe_")) else ""
    results[k]=dict(arm=k,alpha=alpha,**dict(zip(keys,means[k])),
                    tv_recovery=r,fbp_retention=f,tv_lo=np.percentile(br,2.5),tv_hi=np.percentile(br,97.5),
                    fbp_lo=np.percentile(bf,2.5),fbp_hi=np.percentile(bf,97.5))
output(base/"summary.csv",list(results.values()))
sel="low_01"
pairs=[]
for target,ref in [(sel,k) for k in ("A","M50","low_00","low_02","full_match","high_match","old_low16")]+[
        ("eq_low","eq_high"),("reverse_01","A"),("probe_12","M50"),("probe_-2","low_00")]:
    for j,metric in enumerate(keys):
        d=v[target][:,j]-v[ref][:,j]
        pairs.append(dict(target=target,reference=ref,metric=metric,**stats(d,ids)))
output(base/"paired.csv",pairs)
for k in ["check","selected"]:
    r=loadmat(base/f"matlab_{k}.mat")
    assert np.max(r["rel"])<1e-4
    print(k,len(r["rel"]),np.max(r["rel"]))
assert sha256((base/"paired.npz").read_bytes()).hexdigest()==json.loads((base/"protocol.json").read_text())["predictions"]
z=np.load(base/"paired.npz")
m,a=z["M50"].astype(float),z["A"].astype(float)
q=np.fft.rfft(m-a,axis=1)
q[:,0]=0
q[:,17:]=0
delta=np.fft.irfft(q,n=200,axis=1)
d2=(delta**2).mean((1,2))
# Project the correction needed from A onto the learned low-frequency direction.
labels=[]
for i,row in enumerate(read_csv(base/"manifest.csv"),1):
    p=Path(row["path"])
    assert row["split"]=="val" and p.stem==f"case_{i:03d}" and sha256(p.read_bytes()).hexdigest()==row["sha256"]
    y=loadmat(p,variable_names=["sino_clean"])["sino_clean"].astype(np.float32)
    labels.append((y-y.min())/(np.ptp(y)+1e-8))
need=np.fft.rfft(np.stack(labels)-a,axis=1)
need[:,0]=0
need[:,17:]=0
need=np.fft.irfft(need,n=200,axis=1)
ratio=np.sqrt(d2/(need**2).mean((1,2)))
cosine=(delta*need).mean((1,2))*ratio/d2
e0=v["low_00"][:,0]
cross=-(delta*need).mean((1,2))
opt=-cross/d2
np.testing.assert_allclose(opt,cosine/ratio)
print("Positive cosine, ratio > 1, median cosine and ratio",sum(cosine>0),sum(ratio>1),np.median(cosine),np.median(ratio))
def curve(arm):
    return np.stack([v[f"{arm}_{i:02d}"] for i in range(11)])
low=curve("low")
t=np.arange(11)[:,None]/10
np.testing.assert_allclose(e0+2*t*cross+t*t*d2,low[:,:,0],atol=1e-8,rtol=1e-4)
print("Sino quadratic minimum", -cross.mean()/d2.mean())
direction=[]
for i in range(100):
    direction.append(dict(case=i+1,alpha_sino_min=opt[i],inner_product=cross[i],cosine=cosine[i],amplitude_ratio=ratio[i],
                     low_power=d2[i],alpha_tv_mse=low[:,i,4].argmin()/10,alpha_tv_ssim=low[:,i,5].argmax()/10,
                     tv_up_then_down=bool(low[1,i,5]>low[0,i,5] and low[1,i,5]>low[-1,i,5]),
                     fbp_gain=low[1,i,3]-v["A"][i,3],tv_gain=low[1,i,5]-v["M50"][i,5]))
print("Interior optimum",sum(0<r["alpha_tv_ssim"]<1 for r in direction),"rise then fall",sum(r["tv_up_then_down"] for r in direction))
output(base/"directions.csv",direction)
fig,axes=plt.subplots(1,2,figsize=(11.5,4.7),layout="constrained")
for group,label,c in [("low","Low (1–16)","#036958"),("high","High (17–100)","#9f5025"),
                      ("full","Full","#255997"),("reverse","Reverse","#867393")]:
    r=[results[f"{group}_{i:02d}"] for i in range(11)]
    f=np.array([a["fbp_retention"] for a in r])*100
    y=np.array([a["tv_recovery"] for a in r])*100
    axes[0].plot(t[:,0],y,"o-",ms=4,color=c,label=label)
    axes[1].plot(f,y,"o-",ms=4,color=c,label=label)
for ax in axes:
    ax.grid(alpha=.2)
    ax.set_ylabel("TV recovery (%)")
axes[0].set_xlabel("Alpha")
axes[0].set_title("TV recovery by coefficient")
axes[0].legend(fontsize=9)
axes[1].set_title("Validation trade-off")
axes[1].set_xlabel("FBP gain retained (%)")
axes[1].axvline(50,ls="--",color="grey",lw=1)
for name,label,offset in [("low_01","Low 0.1",(10,8)),("full_match","Full matched",(10,3)),("high_match","High matched",(-35,15))]:
    row=results[name]
    xy=row["fbp_retention"]*100,row["tv_recovery"]*100
    axes[1].scatter(*xy,marker="D",s=46,facecolor="#ffcc68",edgecolor="#303645",zorder=10)
    axes[1].annotate(label,xy,xytext=offset,textcoords="offset points",fontsize=9)
fig.savefig(base/"tradeoff.png",dpi=155)
