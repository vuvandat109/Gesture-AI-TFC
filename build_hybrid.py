"""Fit temporal branches and calibrate against the fixed validation partition."""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch.nn import functional as F

from hybrid import ROOT, components, pooled, temporal_net, load_hybrid
from tfc_model import CLASSES


def read_data(path, base):
    hasher = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            hasher.update(block)
    if hasher.hexdigest() != base['info']['data_sha256']:
        raise ValueError('Expected the original Kaggle data.zip')
    split = pd.read_csv(ROOT / 'evaluation_split.csv')
    assert split.groupby('ancestor').split.nunique().max() == 1
    with zipfile.ZipFile(path) as z:
        norm = json.loads(z.read('normalization.json'))
        def read(part):
            index = pd.read_csv(z.open(part + '/index.csv'))
            x = np.load(io.BytesIO(z.read(part + '/X_time_zscore.npy')))
            return index, x * norm['std'] + norm['mean']
        fine, raw = read('fine_tuning')
        pre, additional = read('pretraining')
        manifest = pd.read_csv(z.open('provenance_manifest.csv')).query("partition=='pretrain'")
    assert pre.sample_id.equals(manifest.sample_id) and fine.sample_id.equals(split.sample_id)
    assert set(pre.sample_id).isdisjoint(fine.sample_id)
    def labels(series):
        return torch.LongTensor(series.replace({'rotate': 'circle'}).map(CLASSES.index).values)
    return split, raw, labels(fine.label), additional, labels(manifest.true_label)


def train(x, y, ids, val, seed):
    torch.manual_seed(seed)
    model = temporal_net()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004)
    best, state = -1, None
    for epoch in range(18):
        model.train()
        for idx in torch.tensor(ids[torch.randperm(len(ids)).numpy()]).split(256):
            b = x[idx].roll(int(torch.randint(-3, 4, ())), -1)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(b), y[idx], label_smoothing=.03)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            acc = (model(x[val]).argmax(1) == y[val]).float().mean().item()
            if acc > best:
                best = acc
                state = {k: v.clone() for k, v in model.state_dict().items()}
        print(seed, epoch + 1, acc, best)
    return state


def metrics(p, truth):
    pred = p.argmax(1)
    confidence = p.max(1)
    correct = pred == truth
    high = confidence >= .7
    bins = np.minimum((confidence * 10).astype(int), 9)
    ece = sum(abs((confidence - correct)[bins == i].sum()) for i in range(10))/len(p)
    return dict(accuracy=float(correct.mean()), macro_f1=float(f1_score(truth, pred, average='macro')),
                confidence=float(confidence.mean()), ece=float(ece),
                nll=float(-np.log(p[np.arange(len(p)), truth].clip(1e-12)).mean()),
                brier=float(np.square(p - np.eye(5)[truth]).sum(1).mean()),
                high_count=int(high.sum()), high_correct=int(correct[high].sum()))


def build(args):
    torch.set_num_threads(3)
    bundle = joblib.load(ROOT / 'gesture_real_v1.joblib')
    base = bundle['model']
    split, raw, y, extra, targets = read_data(args.data, bundle)
    t, v, test = [np.flatnonzero(split.split == key) for key in ('train','validation','test')]
    folder = args.out
    folder.mkdir(exist_ok=True)
    path = folder / 'temporal.pt'
    if args.states:
        states = [torch.load(p, weights_only=True) for p in args.states]
    else:
        x = torch.Tensor(np.concatenate([raw, extra])).transpose(1, 2).contiguous()
        a = pooled(x / x[t].std((0, 2))[None, :, None])
        ids = np.r_[t, np.arange(len(raw), len(x))]
        states = [train(a, torch.cat([y, targets]), ids, v, seed) for seed in (0, 2)]
    torch.save(states, path)
    nets = []
    for state in states:
        net = temporal_net()
        net.load_state_dict(state)
        nets.append(net.eval())
    def windows(idx):
        return np.stack([base.prepare(r) for r in raw[idx]])
    scores = components(base, nets, windows(v))
    candidates = []
    for i in range(1, 11):
        w = [i/20] + [(1-i/20)/len(nets)]*len(nets)
        logits = (torch.tensor(w)[:, None, None]*scores).sum(0)
        for j in range(10, 51):
            temp = j/20
            ce = F.cross_entropy(logits/temp, y[v]).item()
            candidates.append((ce, w, temp))
    _, weights, temp = min(candidates)
    print('validation', weights, temp)
    p = ((torch.tensor(weights)[:, None, None]*scores).sum(0)/temp).softmax(1).numpy()
    valid = metrics(p, y[v].numpy())
    print(valid)
    if not args.evaluate:
        return
    version = hashlib.sha256(path.read_bytes()).hexdigest()
    ref = bundle['info']['finetuned_sha256']
    policy = dict(weights=weights, temperature=temp, base_sha256=ref, temporal_sha256=version,
                  model_name='TF-C + temporal CNN', validation=valid,
                  trained_from='TF-C + CNN: 3120 train and 20800 additional manifest-labeled windows')
    policy['model_version'] = hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()
    report = folder / 'hybrid_report.json'
    report.write_text(json.dumps(policy))
    model, _ = load_hybrid(bundle, folder)
    x = windows(test)
    truth = y[test].numpy()
    probs = model.predict_proba(x)
    prior = metrics(base.predict_proba(x), truth)
    held = metrics(probs, truth)
    print('base', prior, 'hybrid', held)
    policy.update(test=held, baseline_test=prior, heldout_test_accuracy=held['accuracy'],
                  heldout_test_macro_f1=held['macro_f1'], test_samples=len(test),
                  test_confusion_matrix=confusion_matrix(truth, probs.argmax(1)).tolist())
    report.write_text(json.dumps(policy, indent=2)+'\n')
    np.savez(folder/'hybrid_predictions.npz', probabilities=probs, labels=truth, indices=test)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--states', nargs=2, type=Path)
    parser.add_argument('--evaluate', action='store_true')
    build(parser.parse_args())
