"""Build a release from a validation decision. Evaluate the test split only here."""

import argparse
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from tfc_model import CLASSES, TunedTFCInference
from train_tfc import prepare, weight_change
from tune_tfc import ROOT, dataset, digest


def save_json(path, content):
    path.write_text(
        json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def export(data, out, decision):
    out.mkdir(exist_ok=False, parents=True)
    selected = json.loads(decision.read_text())["selected"]
    folder = Path(selected["folder"])
    settings = json.loads((folder / "settings.json").read_text())
    weights = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    assert weights["epoch"] == selected["epoch"]
    x, y, split = dataset(
        data, folder / "stats.npz", settings.get("baseline", "global")
    )
    audit = prepare(data, out)[-1]
    assert pd.read_csv(out / "evaluation_split.csv").equals(split)
    audit["source_selection"] = (
        "Kaggle Sensor Logger export. Same sample IDs, ancestors and partitions as the original release."
    )
    save_json(out / "data_audit.json", audit)
    stats = dict(np.load(folder / "stats.npz"))
    policy = {
        "offsets": selected["offsets"],
        "temperature": selected["temperature"],
        "width": selected["width"],
        "baseline": settings.get("baseline", "global"),
    }
    model = TunedTFCInference(weights["model_state_dict"], stats=stats, **policy)
    weights["preprocessing"] = {**policy, **{k: v.tolist() for k, v in stats.items()}}
    torch.save(weights, out / "tfc_finetuned.pt")
    pretrained = ROOT / "models/tfc_pretrained.pt"
    encoder = torch.load(pretrained, weights_only=True, map_location="cpu")[
        "model_state_dict"
    ]
    changes = weight_change(encoder, model._load().encoder.state_dict())
    assert changes["changed_tensors"] > 0
    test = np.flatnonzero(split.split == "test")
    truth = y[test].numpy()
    scores = model.predict_proba(x[test].numpy())
    pred = scores.argmax(1)
    assert np.allclose(scores.sum(1), 1) and np.isfinite(scores).all()
    labels = dict(
        zip(
            CLASSES, ["Vuốt lên", "Vuốt xuống", "Vuốt trái", "Vuốt phải", "Xoay cổ tay"]
        )
    )
    info = dict(
        **audit,
        model_name="TF-C (6-channel, tuned)",
        feature_version="tfc6_v1",
        trained_from="Sensor Logger: 20,800 TF-C pretraining windows and 3,120 supervised training windows",
        evaluation=audit["source_limitation"],
        pretrained_sha256=digest(pretrained),
        finetuned_sha256=digest(out / "tfc_finetuned.pt"),
        torch_version=str(torch.__version__),
        pretraining_epochs=40,
        fine_tuning_epochs=settings["epochs"],
        selected_epoch=selected["epoch"],
        validation_accuracy=selected["accuracy"],
        validation_macro_f1=selected["macro_f1"],
        validation_selection="Maximize validation accuracy, breaking ties by macro-F1. Temperature minimizes validation cross-entropy.",
        preprocessing=weights["preprocessing"],
        fine_tuning=settings,
        seed=42,
        batch_size=128,
        method="TF-C pretraining, supervised fine-tuning of both encoders, projectors and MLP with AdamW and label smoothing",
        paper="Zhang et al., NeurIPS 2022, arXiv:2206.08496",
        selected_checkpoint_accuracy=weights["validation_accuracy"],
        selected_checkpoint_macro_f1=weights["validation_macro_f1"],
        encoder_update=changes,
        heldout_test_accuracy=accuracy_score(truth, pred),
        heldout_test_macro_f1=f1_score(truth, pred, average="macro"),
        test_confusion_matrix=confusion_matrix(truth, pred).tolist(),
        confusion_matrix_labels=CLASSES,
    )
    # The NumPy state already contains the weights. Avoid pickling a second,
    # version-dependent copy of the entire live PyTorch module.
    model._net = None
    joblib.dump(
        {"model": model, "labels": labels, "keys": CLASSES, "info": info},
        out / "gesture_real_v1.joblib",
        compress=3,
    )
    save_json(out / "training_report.json", info)
    save_json(
        out / "classification_report.json",
        classification_report(truth, pred, target_names=CLASSES, output_dict=True),
    )
    np.savez_compressed(
        out / "test_predictions.npz", indices=test, labels=truth, probabilities=scores
    )
    prehistory = [
        r
        for r in json.loads((ROOT / "models/training_history.json").read_text())
        if r["stage"] == "pretrain"
    ]
    save_json(
        out / "training_history.json",
        prehistory + json.loads((folder / "history.json").read_text()),
    )
    shutil.copy2(pretrained, out / pretrained.name)
    shutil.copy2(decision, out / "selection.json")
    print(
        "Correct:",
        sum(pred == truth),
        "accuracy:",
        info["heldout_test_accuracy"],
        "macro-F1:",
        info["heldout_test_macro_f1"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("output", type=Path)
    p.add_argument("--selection", type=Path, default=Path("selection.json"))
    args = p.parse_args()
    export(args.data, args.output, args.selection)
