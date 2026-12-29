"""Select a single TF-C checkpoint and shift policy on validation only."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from tune_tfc import GestureTFC, dataset, predict, smooth


def choose(data, folders):
    torch.set_num_threads(3)
    options = []
    for name in folders:
        folder = Path(name)
        checkpoint = torch.load(
            folder / "best.pt", map_location="cpu", weights_only=True
        )
        net = GestureTFC()
        net.load_state_dict(checkpoint["model_state_dict"])
        stats = folder / "stats.npz"
        settings = json.loads((folder / "settings.json").read_text())
        x, y, split = dataset(data, stats, settings.get("baseline", "global"))
        x = smooth(x, settings["smooth"])
        val = np.flatnonzero(split.split == "validation")
        offsets = [0, -5, 5, -10, 10, -15, 15, -20, 20, -25, 25, -30, 30, -35, 35]
        logits = []
        for index, shift in enumerate(offsets, 1):
            logits.append(predict(net, x[val], [shift]))
            if index not in (1, 5, 9, 15):
                continue
            avg = torch.stack(logits).mean(0)
            pred = avg.argmax(1)
            acc = (pred == y[val]).double().mean().item()
            f1 = f1_score(y[val], pred, average="macro")
            temps = [i / 20 for i in range(10, 81)]
            ce = [
                torch.nn.functional.cross_entropy(avg / t, y[val]).item() for t in temps
            ]
            entry = {
                "folder": name,
                "baseline": settings.get("baseline", "global"),
                "width": settings["smooth"],
                "epoch": checkpoint["epoch"],
                "offsets": offsets[:index],
                "temperature": temps[int(np.argmin(ce))],
                "accuracy": acc,
                "macro_f1": f1,
            }
            options.append(entry)
            print(entry, flush=True)
    winner = max(options, key=lambda x: (x["accuracy"], x["macro_f1"]))
    Path("selection.json").write_text(
        json.dumps({"selected": winner, "validation": options}, indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data")
    parser.add_argument("folders", nargs="+")
    args = parser.parse_args()
    choose(args.data, args.folders)
