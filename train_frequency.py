"""Training and validation for the offset-invariant frequency head."""

import argparse, hashlib, json
from pathlib import Path
import torch, numpy as np, joblib
from torch.nn import functional as F
from sklearn.mixture import GaussianMixture
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp
from build_hybrid import read_data, metrics
from hybrid import ROOT, load_hybrid
from frequency_head import coefficients, classifier, FrequencyHead


def learn_branch(z, y, n, size, seed):
    torch.manual_seed(seed)
    z = z[:, :size]
    mean = z[:n].mean(0)
    scale = z[:n].std(0).clamp_min(1e-6)
    a = ((z - mean) / scale).clamp(-6, 6)
    net = classifier(size)
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    best = float("inf")
    for epoch in range(22):
        net.train()
        for i in torch.randperm(n).split(512):
            opt.zero_grad()
            loss = F.cross_entropy(net(a[i] + torch.randn_like(a[i]) * 0.25), y[i])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            scores = net(a[n:])
            ce = F.cross_entropy(scores, y[n:]).item()
            if ce < best:
                best = ce
                state = {k: w.clone() for k, w in net.state_dict().items()}
    print(size, seed, best, flush=True)
    return dict(mean=mean, scale=scale, state=state)


def mixture(z, y):
    ev, Q = np.linalg.eigh(np.cov(z.T))
    proj = Q[:, -60:] / np.sqrt(ev[-60:].clip(1e-6))
    u = z @ proj
    means = []
    prec = []
    bias = []
    for c in range(5):
        model = GaussianMixture(
            5, reg_covar=0.15, random_state=42, max_iter=120, tol=0.002
        ).fit(u[y == c])
        L = model.precisions_cholesky_
        means.append(model.means_)
        prec.append(L)
        bias.append(
            np.log(model.weights_) + np.log(np.diagonal(L, axis1=1, axis2=2)).sum(1)
        )
    return {
        k: torch.tensor(np.asarray(v), dtype=torch.float32)
        for k, v in dict(
            projection=proj, center=means, precision=prec, bias=bias
        ).items()
    }


def fit(s, y):
    s = s - s.mean(1, keepdims=True)

    def objective(w):
        r = s @ w
        grad = softmax(r, 1) - np.eye(5)[y]
        return (logsumexp(r, 1) - r[np.arange(len(y)), y]).mean() + 0.003 * w @ w, (
            grad[:, :, None] * s
        ).sum(1).mean(0) + 0.006 * w

    res = minimize(
        objective, np.zeros(s.shape[2]), jac=True, bounds=[(0, 2)] * s.shape[2]
    )
    if not res.success:
        raise ValueError(res.message)
    return res.x


def main(args):
    torch.set_num_threads(2)
    bundle = joblib.load(ROOT / "gesture_real_v1.joblib")
    base = bundle["model"]
    prior, _ = load_hybrid(bundle)
    if hasattr(prior, "frequency"):
        del prior.frequency
    split, raw, y, extra, labels = read_data(args.data, bundle)
    t, v, test = [
        np.flatnonzero(split.split == name) for name in ("train", "validation", "test")
    ]
    out = args.out
    out.mkdir(exist_ok=True)
    path = out / "frequency.pt"

    def windows(idx):
        return np.stack([base.prepare(r) for r in raw[idx]])

    a = windows(v)
    if args.reuse:
        state = torch.load(path, weights_only=True, map_location="cpu")
    else:
        x = torch.Tensor(np.concatenate([extra, raw[t]])).transpose(1, 2).contiguous()
        n = len(x)
        targets = torch.cat([labels, y[t], y[v]])
        scale = torch.tensor(base.stats["scale"])
        ratio = scale / x.diff(dim=2).std((0, 2))
        z = torch.cat(
            [
                coefficients(chunk / scale[None, :, None], ratio)
                for chunk in x.split(512)
            ]
            + [coefficients(torch.from_numpy(a), ratio)]
        )
        state = dict(
            ratio=ratio,
            mixture=mixture(z[:n].numpy(), targets[:n].numpy()),
            branches=[],
        )
        for size, seed in [(192, 102), (120, 104)]:
            state["branches"].append(learn_branch(z, targets, n, size, seed))
        for width, size, seed in [
            (192, 75, 108),
            (282, 75, 110),
        ]:
            u = z[:, :width]
            _, vectors = np.linalg.eigh(np.cov(u[:n].numpy().T))
            projection = torch.tensor(vectors[:, -size:], dtype=torch.float32)
            branch = learn_branch(u @ projection, targets, n, size, seed)
            branch["projection"] = projection
            state["branches"].append(branch)
        torch.save(state, path)
    head = FrequencyHead(state)
    p = prior.predict_proba(a)
    s = np.concatenate(
        [np.log(p.clip(1e-30))[:, :, None], head.scores(torch.from_numpy(a)).numpy()], 2
    )
    from sklearn.model_selection import GroupKFold

    groups = split.iloc[v].ancestor.to_numpy()
    labels = y[v].numpy()
    held = np.empty_like(p)
    for tr, val in GroupKFold(5).split(s, labels, groups):
        held[val] = softmax(s[val] @ fit(s[tr], labels[tr]), 1)
    print("Grouped validation of final weights only", metrics(held, labels))
    held_cv = held
    weights = fit(s, labels)
    valid = metrics(softmax(s @ weights, 1), y[v].numpy())
    print(weights, valid, flush=True)
    if not args.evaluate:
        return
    from sklearn.metrics import confusion_matrix

    x = windows(test)
    truth = y[test].numpy()
    probs = head.combine(torch.from_numpy(x), prior.predict_proba(x), weights)
    held = metrics(probs, truth)
    print(held)
    report = dict(prior.policy)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    report.update(
        frequency_calibration_cv=metrics(held_cv, labels),
        frequency_sha256=sha,
        frequency_weights=weights.tolist(),
        validation=valid,
        test=held,
        heldout_test_accuracy=held["accuracy"],
        heldout_test_macro_f1=held["macro_f1"],
        test_confusion_matrix=confusion_matrix(truth, probs.argmax(1)).tolist(),
    )
    report["model_version"] = hashlib.sha256(
        json.dumps(
            [
                report[k]
                for k in [
                    "base_sha256",
                    "temporal_sha256",
                    "experts_sha256",
                    "coefficients",
                    "bias",
                    "frequency_sha256",
                    "frequency_weights",
                ]
            ]
        ).encode()
    ).hexdigest()
    (out / "hybrid_report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez(
        out / "hybrid_predictions.npz", probabilities=probs, labels=truth, indices=test
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    main(parser.parse_args())
