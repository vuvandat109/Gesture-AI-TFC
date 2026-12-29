"""Calibrated late fusion. The original TF-C artifact remains independently usable."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tfc_model import TunedTFCInference

ROOT = Path(__file__).resolve().parent / "models"


def temporal_net():
    return nn.Sequential(
        nn.Conv1d(6, 32, 5, padding=2),
        nn.BatchNorm1d(32),
        nn.GELU(),
        nn.Conv1d(32, 32, 5, padding=2),
        nn.BatchNorm1d(32),
        nn.GELU(),
        nn.Conv1d(32, 48, 5, 2, 2),
        nn.BatchNorm1d(48),
        nn.GELU(),
        nn.AdaptiveAvgPool1d(3),
        nn.Flatten(),
        nn.Dropout(0.3),
        nn.Linear(144, 5),
    )


def pooled(x):
    return F.avg_pool1d(x - x.mean(2, keepdim=True), 6, 4, 2)


@torch.inference_mode()
def components(base, networks, x):
    x = np.asarray(x, dtype=np.float32).reshape(-1, 6, 178)
    scores = [torch.from_numpy(base.predict_proba(x)).clamp_min(1e-12).log()]
    a = pooled(torch.from_numpy(x))
    for model in networks:
        scores.append(torch.stack([model(a.roll(i, -1)) for i in range(-3, 4)]).mean(0))
    return torch.stack(scores)


class Hybrid(TunedTFCInference):
    def __init__(self, base, networks, policy):
        self.__dict__.update(vars(base))
        self.base = base
        self.networks = networks
        self.policy = policy

    def predict_proba(self, x):
        scores = components(self.base, self.networks, x)
        if hasattr(self, "experts"):
            values = torch.from_numpy(
                np.asarray(x, dtype=np.float32).reshape(-1, 6, 178)
            )
            prior = self.experts.predict(values, scores, self.policy)
            if hasattr(self, "frequency"):
                return self.frequency.combine(
                    values, prior, self.policy["frequency_weights"]
                )
            return prior
        weights = torch.tensor(self.policy["weights"])[:, None, None]
        logits = (weights * scores).sum(0) / self.policy["temperature"]
        return logits.softmax(1).numpy()


def load_hybrid(bundle, folder=ROOT):
    report = json.loads((folder / "hybrid_report.json").read_text())
    weights = folder / "temporal.pt"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != report["temporal_sha256"]:
        raise ValueError("Temporal model checksum mismatch")
    if bundle["info"]["finetuned_sha256"] != report["base_sha256"]:
        raise ValueError("TF-C version mismatch")
    networks = []
    for state in torch.load(weights, weights_only=True, map_location="cpu"):
        net = temporal_net()
        net.load_state_dict(state)
        networks.append(net.eval())
    if len(networks) + 1 != len(report["weights"]):
        raise ValueError("Fusion weights mismatch")
    model = Hybrid(bundle["model"], networks, report)
    if "experts_sha256" in report:
        from spectral import SensorExperts

        path = folder / "experts.pt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["experts_sha256"]:
            raise ValueError("Sensor expert checksum mismatch")
        model.experts = SensorExperts(
            torch.load(path, weights_only=True, map_location="cpu")
        )
    if "frequency_sha256" in report:
        from frequency_head import FrequencyHead

        path = folder / "frequency.pt"
        if (
            not hasattr(model, "experts")
            or hashlib.sha256(path.read_bytes()).hexdigest()
            != report["frequency_sha256"]
        ):
            raise ValueError("Frequency head or dependencies do not match")
        state = torch.load(path, weights_only=True, map_location="cpu")
        if len(report["frequency_weights"]) != len(state["branches"]) + 2:
            raise ValueError("Invalid frequency weights")
        model.frequency = FrequencyHead(state)
    return model, {**bundle["info"], **report}
