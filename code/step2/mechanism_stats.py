"""Aggregate case-paired interventions and plot transfer tradeoffs."""
from pathlib import Path
import numpy as np
from summarize_sensitivity import SEEDS, read_csv, output, stats, plt

root = Path("experiments/results/mechanism_v1/confirm")
summary, pairs = [], []
keys = ["fbp","tv","mse","reproj","adj","outside","dc","k1_3","k4_15","k16_100"]
fig, axes = plt.subplots(1,2,figsize=(12,5),layout="constrained")
for ax,split,n in zip(axes,["ID","OOD"],[100,50]):
    rows = read_csv(root/(split+".csv"))
    data = {(int(r["case"]),int(r["seed"]),r["arm"]):[float(r[k]) for k in keys] for r in rows}
    names = list(dict.fromkeys(r["arm"] for r in rows))
    assert len(data)==len(rows)==n*len(SEEDS)*len(names) and len(names)==10
    matrix = {name:np.array([[data[i,s,name] for s in SEEDS] for i in range(1,n+1)]) for name in names}
    ids = np.random.default_rng(4729).integers(0,n,(10000,n))
    for name,v in matrix.items():
        np.testing.assert_allclose(v[:,:,6:].sum(2),v[:,:,2],atol=1e-8,rtol=1e-5)
        summary.append(dict(split=split,arm=name,**dict(zip(keys,v.mean((0,1))))))
        for ref in ["M50","A","mean","low16","proj16","S","combined"]:
            if name==ref:
                continue
            for j,k in enumerate(keys[:4]):
                d = v[:,:,j]-matrix[ref][:,:,j]
                pairs.append(dict(split=split,arm=name,ref=ref,metric=k,**stats(d.mean(1),ids),
                                  **dict(zip(map(str,SEEDS),d.mean(0)))))
    print(split,"maximum absolute DC SSIM change",abs(matrix["dc"][:,:,0]-matrix["M50"][:,:,0]).max())
    for name in ["A","M50","S","mean","low16","reverse","proj16","proj64","combined"]:
        x,y = matrix[name].mean((0,1))[:2]
        color = "#b03d23" if name=="combined" else "#116658" if name=="low16" else "#28527f"
        ax.scatter(x,y,color=color,s=42)
        dx,dy = {"combined":(-65,9),"low16":(6,-12),"proj64":(-20,10),
                 "A":(5,-15),"M50":(-35,6),"S":(6,-12),"reverse":(5,6),
                 "mean":(-27,-14),"proj16":(-34,6)}[name]
        if split=="OOD":
            dx,dy = {"combined":(15,-12),"low16":(-50,-14),"proj64":(10,12),
                     "A":(-18,14),"M50":(10,4),"S":(-6,-15),"reverse":(-25,9),
                     "mean":(5,-10),"proj16":(-12,-28)}[name]
        elif name=="combined":
            dx,dy = 9,13
        ax.annotate(name,(x,y),xytext=(dx,dy),textcoords="offset points",color=color,
                    arrowprops=dict(arrowstyle="-",lw=.6,color=color))
    ax.margins(.2)
    ax.grid(alpha=.2)
    ax.set(xlabel="FBP SSIM",ylabel="TV SSIM",title=f"{split}   /   {n} phantoms")
fig.savefig(root/"tradeoff.png",dpi=145)
output(root/"means.csv",summary)
output(root/"paired.csv",pairs)
