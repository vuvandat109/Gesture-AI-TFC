"""Fit only on training groups. Validation selects epochs and calibrates fusion."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp
from sklearn.metrics import confusion_matrix

from build_hybrid import read_data, metrics
from hybrid import ROOT, components, load_hybrid
from spectral import (
    SensorExperts,
    noise_net,
    noise_input,
    residual_net,
    residual_input,
    spectral_input,
)


def train_noise(x, y, seed, cut):
    torch.manual_seed(seed + 13)
    a = noise_input(x, seed)
    m = noise_net()
    o = torch.optim.AdamW(m.parameters(), lr=0.004)
    best = 20
    for e in range(16):
        m.train()
        for i in torch.randperm(cut).split(512):
            b = a[i]
            b = b.roll(int(torch.randint(-3, 4, ())), -1)
            o.zero_grad()
            loss = F.cross_entropy(m(b), y[i])
            loss.backward()
            o.step()
        m.eval()
        with torch.no_grad():
            q = m(a[cut:])
            ce = F.cross_entropy(q, y[cut:]).item()
            if ce < best:
                best = ce
                state = {k: w.clone() for k, w in m.state_dict().items()}
    return state


def train_residual(x, y, seed, cut):
    torch.manual_seed(seed + 88)
    a = residual_input(x, seed)
    m = residual_net()
    o = torch.optim.AdamW(m.parameters(), lr=0.004)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(o, 24)
    best = 20
    for e in range(24):
        m.train()
        for i in torch.randperm(cut)[:10000].split(256):
            b = a[i]
            b = F.pad(b, (4, 4), mode="reflect")
            off = int(torch.randint(0, 9, ()))
            b = b[:, :, off : off + a.shape[2]] + 0.065 * torch.randn_like(a[i])
            o.zero_grad()
            loss = F.cross_entropy(m(b), y[i])
            loss.backward()
            o.step()
        sched.step()
        m.eval()
        with torch.no_grad():
            q = m(a[cut:])
            ce = F.cross_entropy(q, y[cut:]).item()
            if ce < best:
                best = ce
                state = {k: w.clone() for k, w in m.state_dict().items()}
    return state


def fit_classes(b, y):
    result = []
    for label in range(5):
        u = b[y == label]
        ev, axes = torch.linalg.eigh(torch.cov(u.double().T))
        keep = ev > 1.6
        result.append(
            (u.mean(0), axes[:, keep].float().contiguous(), (ev[keep] - 1.6).float())
        )
    return result


def calibrate(scores, y):
    s = scores.numpy().astype(float)
    s -= s.mean(1, keepdims=True)

    def objective(w):
        r = s @ w[:-5] + w[-5:]
        grad = softmax(r, 1) - np.eye(5)[y]
        loss = (logsumexp(r, 1) - r[np.arange(len(y)), y]).mean() + 0.004 * w @ w
        return (
            loss,
            np.r_[(grad[:, :, None] * s).sum(1).mean(0), grad.mean(0)] + 0.008 * w,
        )

    opt = minimize(
        objective,
        np.zeros(s.shape[2] + 5),
        bounds=[(0, 2)] * s.shape[2] + [(-1, 1)] * 5,
        jac=True,
    )
    if not opt.success:
        raise ValueError(opt.message)
    return dict(coefficients=opt.x[:-5].tolist(), bias=opt.x[-5:].tolist())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(args):
    torch.set_num_threads(4)
    bundle = joblib.load(ROOT / "gesture_real_v1.joblib")
    base = bundle["model"]
    model, info = load_hybrid(bundle)
    split, raw, y, extra, labels = read_data(args.data, bundle)
    t, v, test = [
        np.flatnonzero(split.split == name) for name in ("train", "validation", "test")
    ]
    x = (
        torch.Tensor(np.concatenate([extra, raw[t], raw[v]]))
        .transpose(1, 2)
        .contiguous()
    )
    targets = torch.cat([labels, y[t], y[v]])
    cut = len(extra) + len(t)
    scale = x[len(extra) : cut].std((0, 2))
    ratio = scale / x[:cut].diff(dim=2).std((0, 2))
    x = x / scale[None, :, None]
    b = spectral_input(x[:cut], ratio)
    state = dict(classes=fit_classes(b, targets[:cut]), ratio=ratio)
    if args.cache:

        def cached(name):
            return torch.load(args.cache / name, weights_only=True, map_location="cpu")

        state.update(
            cnns=[cached(f"d{i}.pt") for i in range(4)], residual=cached("r0.pt")
        )
    else:
        state.update(
            cnns=[train_noise(x, targets, i, cut) for i in range(4)],
            residual=train_residual(x, targets, 0, cut),
        )
    out = args.out
    out.mkdir(exist_ok=True)
    path = out / "experts.pt"
    torch.save(state, path)
    experts = SensorExperts(state)

    def windows(ids):
        return np.stack([base.prepare(r) for r in raw[ids]])

    a = windows(v)
    original = components(base, model.networks, a)
    policy = calibrate(experts.scores(torch.from_numpy(a), original), y[v].numpy())
    # Rebuilding the first stage invalidates all downstream calibration.
    if hasattr(model, "frequency"):
        del model.frequency
    report = {k: v for k, v in model.policy.items() if not k.startswith("frequency_")}
    report.update(
        policy, model_name="TF-C + CNN + spectral fusion", experts_sha256=digest(path)
    )
    report["model_version"] = hashlib.sha256(
        json.dumps(
            [
                report[k]
                for k in (
                    "experts_sha256",
                    "base_sha256",
                    "temporal_sha256",
                    "coefficients",
                    "bias",
                )
            ]
        ).encode()
    ).hexdigest()
    model.experts = experts
    model.policy = report
    report["validation"] = metrics(model.predict_proba(a), y[v].numpy())
    print(report["validation"], policy)
    if not args.evaluate:
        return
    truth = y[test].numpy()
    probs = model.predict_proba(windows(test))
    held = metrics(probs, truth)
    print(held)
    report.update(
        test=held,
        heldout_test_accuracy=held["accuracy"],
        heldout_test_macro_f1=held["macro_f1"],
        test_confusion_matrix=confusion_matrix(truth, probs.argmax(1)).tolist(),
    )
    (out / "hybrid_report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez(
        out / "hybrid_predictions.npz", probabilities=probs, labels=truth, indices=test
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--evaluate", action="store_true")
    build(parser.parse_args())
