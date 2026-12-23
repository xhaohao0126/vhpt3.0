"""Export identical predictions for paired FBP and synthetic MATLAB TV."""
import argparse
import numpy as np
import scipy.io as sio
import torch
from calibrate_fbp import DEVICE, digest, ev, table, train, write_json
from confirm_candidates import ROOT, SEEDS, ARMS, models
from evaluate_paired import read
from generate_shift import sha

DATA = ROOT / "holdout"
KEYS = [(0,"R"), (0,"C")] + [(s,a) for s in SEEDS for a in ARMS]
NAMES = [f"{a}_{s}" for s,a in KEYS]


def item(row):
    with np.load(DATA / (row["case"]+".npz")) as arrays:
        assert all(sha(arrays[k])==row[k] for k in arrays.files)
        return tuple(train.Step2MatDataset._normalize01(arrays[k]) for k in ("mu","sino_clean","sino_blur"))


def metrics(row, key, image, mu, pred, y):
    seed,arm = key
    values = dict(ssim=ev.calculate_ssim(image,mu),psnr=ev.calculate_psnr(image,mu),
                  sino_mse=float(np.mean((pred-y)**2)))
    assert np.isfinite(list(values.values())).all()
    return dict(case=row["case"],split=row["split"],tv=row["tv"],seed=seed,arm=arm,**values)


@torch.no_grad()
def predict(rows):
    nets = models()
    op = train.DifferentiableFBP().to(DEVICE)
    dest = ROOT / "tv_inputs"
    dest.mkdir(exist_ok=False)
    records = []
    for row in rows:
        mu,y,x = item(row)
        tensor = ev.to_model_tensor(x, DEVICE)
        predictions = [x,y]+[ev.tensor_to_array(nets[key](tensor)) for key in KEYS[2:]]
        sino = np.stack(predictions)
        images = op(torch.from_numpy(sino[:,None]).to(DEVICE))[:,0].cpu().numpy()
        for key, img, pred in zip(KEYS,images,sino):
            records.append(metrics(row,key,img,mu,pred,y))
        if row["tv"]:
            sio.savemat(dest/(row["case"]+".mat"),
                        dict(deblurred_sinogram=sino.transpose(1,2,0), labels=np.array(NAMES), fbp=images, mu=mu))
    assert len(records)==2100 and len(list(dest.glob("*.mat")))==20
    table(ROOT/"fbp.csv",records)
    write_json(ROOT/"predictions.json", {p.name:digest(p) for p in dest.glob("*.mat")})


def collect(rows):
    records = []
    inputs = read(ROOT/"predictions.json")
    for row in rows:
        if not row["tv"]:
            continue
        name = row["case"]+".mat"
        path = ROOT/"tv_inputs"/name
        assert digest(path)==inputs[name]
        inp = sio.loadmat(path)
        out = sio.loadmat(ROOT/"tv_outputs"/name)
        assert [s.strip() for s in out["labels"].ravel()]==NAMES
        mu, y, _ = item(row)
        for j,key in enumerate(KEYS):
            image = out["reconstruction"][:,:,j].astype(np.float32)
            pred = inp["deblurred_sinogram"][:,:,j]
            rec = metrics(row,key,image,mu,pred,y)
            rec["residual"] = float(out["residual"].ravel()[j])
            assert np.isfinite(rec["residual"])
            records.append(rec)
    assert len(records)==280
    table(ROOT/"tv.csv",records)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=["predict","collect"])
    torch.set_num_threads(2)
    train.set_seed(SEEDS[0])
    rows = read(DATA/"protocol.json")["cases"]
    (predict if p.parse_args().stage=="predict" else collect)(rows)
