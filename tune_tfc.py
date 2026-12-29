"""Fine-tune the project's two-branch TF-C model on its fixed grouped split."""

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.nn import functional as F

from tfc_model import CLASSES, GestureTFC, prepare_sensor_window, smooth
from train_tfc import digest

ROOT = Path(__file__).resolve().parent


def dataset(archive, stats_path, baseline="global"):
    split = pd.read_csv(ROOT / "models/evaluation_split.csv")
    with zipfile.ZipFile(archive) as z:
        root = next(
            k[: -len("fine_tuning/index.csv")]
            for k in z.namelist()
            if k.endswith("fine_tuning/index.csv")
        )
        index = pd.read_csv(z.open(root + "fine_tuning/index.csv"))
        assert index.sample_id.equals(split.sample_id)
        x = np.load(io.BytesIO(z.read(root + "fine_tuning/X_time_zscore.npy")))
        labels = index.label.replace({"rotate": "circle"}).map(CLASSES.index)
        assert split.groupby("ancestor").split.nunique().max() == 1
        assert split.sample_id.is_unique and x.shape == (5200, 178, 6)
        assert split.split.value_counts().to_dict() == {
            "train": 3120,
            "validation": 1040,
            "test": 1040,
        }
        assert (pd.crosstab(split.split, labels).loc["test"] == 208).all()
        norm = json.loads(z.read(root + "normalization.json"))
        raw = x.astype(np.float64) * norm["std"] + norm["mean"]
        training = raw[split.split == "train"]
        center = training.mean(axis=(0, 1)).astype(np.float32)
        scale = training.std(axis=(0, 1)).clip(1e-6).astype(np.float32)
        np.savez(stats_path, center=center, scale=scale)
        windows = np.stack(
            [prepare_sensor_window(a, center, scale, baseline) for a in raw]
        )
        return torch.from_numpy(windows), torch.tensor(labels.values), split


def augment(x, width, warp=False):
    if warp:
        # Each sensor axis follows the same clock. Keep the direction of travel.
        grid = torch.linspace(-1, 1, x.shape[-1])[None, :]
        rate = torch.empty(len(x), 1).uniform_(0.78, 1.22)
        times = grid * rate + torch.empty(len(x), 1).uniform_(-0.08, 0.08)
        coords = torch.stack((times, torch.zeros_like(times)), dim=-1)
        x = F.grid_sample(
            x.unsqueeze(2),
            coords.unsqueeze(1),
            padding_mode="reflection",
            align_corners=True,
        ).squeeze(2)
        x = x * torch.empty(len(x), 6, 1).uniform_(0.85, 1.15)

    positions = torch.arange(x.shape[-1])[None, None, :]
    shifts = torch.randint(-width, width + 1, (len(x), 1, 1))
    pos = (positions + shifts) % x.shape[-1]
    shifted = x.gather(2, pos.expand_as(x))
    return shifted + 0.035 * torch.randn_like(x)


@torch.inference_mode()
def predict(net, x, offsets=(0,)):
    net.eval()
    return torch.cat(
        [
            torch.stack([net(batch.roll(k, -1)) for k in offsets]).mean(0)
            for batch in x.split(128)
        ]
    )


def main(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    out = Path(args.output)
    out.mkdir(exist_ok=False)
    x, y, split = dataset(args.data, out / "stats.npz", args.baseline)
    x = smooth(x, args.smooth)
    (out / "settings.json").write_text(json.dumps(vars(args), indent=2))
    train = np.flatnonzero(split.split == "train")
    val = np.flatnonzero(split.split == "validation")
    net = GestureTFC()
    pretrained = ROOT / "models/tfc_pretrained.pt"
    report = json.loads((ROOT / "models/training_report.json").read_text())
    assert digest(pretrained) == report["pretrained_sha256"]
    net.encoder.load_state_dict(
        torch.load(pretrained, map_location="cpu", weights_only=True)[
            "model_state_dict"
        ]
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.epochs, eta_min=0.00003
    )
    history = []
    best = (-1, -1)
    for epoch in range(1, args.epochs + 1):
        net.train()
        loss_sum = 0.0
        for ids in torch.tensor(train)[torch.randperm(len(train))].split(128):
            xb = augment(x[ids], args.shift, args.warp)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(xb), y[ids], label_smoothing=0.08)
            loss_sum += loss.item() * len(ids)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
        schedule.step()
        guesses = predict(net, x[val]).argmax(1)
        acc = (guesses == y[val]).double().mean().item()
        f1 = float(f1_score(y[val], guesses, average="macro"))
        history.append(
            {
                "stage": "fine_tune",
                "epoch": epoch,
                "train_ce": loss_sum / len(train),
                "validation_accuracy": acc,
                "validation_macro_f1": f1,
            }
        )
        if (acc, f1) > best:
            best = (acc, f1)
            torch.save(
                dict(model_state_dict=net.state_dict(), classes=CLASSES, **history[-1]),
                out / "best.pt",
            )
        print(epoch, round(acc, 4), round(f1, 4), flush=True)
        (out / "history.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--baseline", choices=["global", "mean", "median", "edges"], default="global"
    )
    p.add_argument("--warp", action="store_true")
    p.add_argument("--smooth", type=int, choices=[1, 5, 9, 15], default=9)
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--lr", type=float, default=0.0006)
    p.add_argument("--shift", type=int, default=12)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--threads", type=int, default=4)
    main(p.parse_args())
