"""Exploratory real CGO transfer. The pseudo-time scale is a hypothesis."""
import numpy as np
import scipy.io as sio
from scipy.interpolate import interp1d
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tv_transfer import TV, OUT, DEVICE, torch, train, models, table
from calibrate_fbp import digest
from generate_dataset import radon_like_transform, normalize01
from calibrate_fbp import phantom_set


def fold(raw,extent):
    assert raw.shape==(256,100) and np.isfinite(raw).all()
    t = ((np.arange(200)+.5)/100-1)*extent
    a = np.arange(100)*1.8
    z = interp1d(np.linspace(-3,3,256),raw,axis=0)(t)
    interp = interp1d(np.linspace(0,360,100),z,axis=1)
    one, two = interp(a), interp(a+180)[::-1]
    return (one+two)/2, np.linalg.norm(one-two)/np.linalg.norm(one)


def check(op):
    mu = phantom_set()["double"]
    ref = radon_like_transform(mu, 100, 200)
    periodic = np.concatenate((ref,ref[::-1],ref[:,:1]),axis=1)
    z = interp1d(np.arange(201)*1.8,periodic,axis=1)(np.linspace(0,360,100))
    sampled = interp1d(((np.arange(200)+.5)/100-1)*2,z,axis=0,bounds_error=False,
                       fill_value=0)(np.linspace(-3,3,256))
    folded, err = fold(sampled,2)
    im = op(torch.tensor(folded[None,None],device=DEVICE,dtype=torch.float32))[0,0].cpu().numpy()
    distances = [float(np.linalg.norm(im-r)) for r in (mu,mu.T,mu[::-1],mu[:,::-1])]
    assert distances[0]<min(distances[1:]) and err<.1
    print("Synthetic round trip",distances,err)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    tv = TV()
    nets = models()
    op = train.DifferentiableFBP().to(DEVICE)
    check(op)
    folder = OUT/"tank"
    folder.mkdir(exist_ok=True)
    rows = []
    for extent in [2,3]:
        fig,axes = plt.subplots(6,5,figsize=(9,10.9),layout="constrained")
        for j,path in enumerate(sorted(Path("experiments/results/runs/CGO_sinograms").glob("Data_S[123]_*.mat"))):
            raw = sio.loadmat(path)["sinogram"]
            z,err = fold(raw,extent)
            x = torch.tensor(normalize01(z),device=DEVICE)[None,None]
            preds = torch.cat([x]+[net(x) for net in nets.values()])[:,0]
            fbp = op(preds[:,None])[:,0].cpu().numpy()
            _,v,move = next(tv.solve(preds,[320]))
            assert torch.isfinite(v).all() and np.isfinite(fbp).all()
            label = path.stem.split("_")[1]
            rows.append(dict(case=label,extent=extent,raw_min=raw.min(),raw_max=raw.max(),
                folded_min=z.min(),folded_max=z.max(),half_turn_disagreement=err,sha256=digest(path)))
            sio.savemat(folder/f"{label}_t{extent}.mat",dict(raw=raw,folded=z,
                labels=["input"]+[f"{a}_{s}" for s,a in nets],sino=preds.cpu().numpy(),
                fbp=fbp,tv=v.cpu().numpy(),relative_step=move.cpu().numpy()))
            for h,arr in enumerate([fbp,v.cpu().numpy()]):
                for i,im in enumerate(arr[:5]):
                    ax = axes[2*j+h,i]
                    ax.imshow(normalize01(im),vmin=0,vmax=1,cmap="gray")
                    ax.set(xticks=[],yticks=[])
                    if i==0:
                        ax.set_ylabel(label+"  "+["FBP","TV"][h])
                    if j+h==0:
                        ax.set_title(["Input","A","B","M50","S"][i])
        fig.suptitle(f"Measured CGO   |   t in [-{extent}, {extent}]   |   Seed 20260622   |   Per-image scaling")
        fig.savefig(folder/f"t{extent}.png",dpi=120)
        plt.close(fig)
    assert len(rows)==6
    table(folder/"mapping.csv",rows)


if __name__=="__main__":
    main()
