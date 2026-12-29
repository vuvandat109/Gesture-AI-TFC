"""Noise-scaled CNNs and low-rank class likelihoods for six-channel windows."""

import torch
from torch import nn
from torch.nn import functional as F


def noise_net():
    return nn.Sequential(
        nn.Conv1d(6, 32, 7, padding=3),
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
        nn.Dropout(0.25),
        nn.Linear(144, 5),
    )


def noise_input(x, k):
    x = x - x.mean(2, keepdim=True)
    scale = x.diff(dim=2).square().mean((1, 2), keepdim=True).sqrt().clamp_min(0.01)
    x = x / scale
    if k in [0, 2]:
        r = torch.linspace(-1, 1, 178)
        x = x - ((x * r).sum(2, keepdim=True) / r.square().sum()) * r
    if k >= 2:
        x = x - F.avg_pool1d(F.pad(x, (20, 20), mode="reflect"), 41, 1)
    return F.avg_pool1d(x, 6, 4, 2)


class Res(nn.Module):
    def __init__(self, dil):
        super().__init__()
        self.body = nn.Sequential(
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Conv1d(32, 32, 5, padding=2 * dil, dilation=dil),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Dropout1d(0.1),
            nn.Conv1d(32, 32, 3, padding=1),
        )

    def forward(self, x):
        return self.body(x) + x


def residual_net():
    return nn.Sequential(
        nn.Conv1d(6, 32, 5, padding=2),
        Res(1),
        Res(2),
        Res(4),
        nn.BatchNorm1d(32),
        nn.SiLU(),
        nn.AdaptiveAvgPool1d(3),
        nn.Flatten(),
        nn.Linear(96, 5),
    )


def residual_input(x, seed):
    x = x - x.mean(2, keepdim=True)
    scale = x.diff(dim=2).square().mean((1, 2), keepdim=True).sqrt().clamp_min(0.01)
    x = x / scale
    if seed == 1:
        r = torch.linspace(-1, 1, 178)
        x = x - ((x * r).sum(2, keepdim=True) / r.square().sum()) * r
    return F.avg_pool1d(x, 8, 5, 2)


def spectral_input(x, ratio):
    # Convert the app's per-axis scaling to training-set difference scaling.
    x = x * ratio[None, :, None]
    x = x - x.mean(2, keepdim=True)
    n = torch.arange(178, dtype=torch.float64)
    basis = (
        torch.cos(torch.pi / 178 * (n + 0.5) * n[:, None]) * (2 / 178) ** 0.5
    ).float()
    coeff = (x @ basis.T).transpose(1, 2)
    noise = coeff[:, 80:].std((1, 2), correction=0).clamp_min(0.01)
    b = coeff[:, 1:60].flatten(1) / noise[:, None]
    return b / b.square().mean(1, keepdim=True).clamp_min(1e-8).pow(0.25)


def likelihood(b, classes):
    # Mix weak and strong motion hypotheses in each learned signal subspace.
    strength = torch.tensor([0.01, 0.1, 0.3, 0.6, 1, 2, 4, 10])
    scores = []
    for mean, axes, variance in classes:
        energy = ((b - mean) @ axes).square()
        h = variance[:, None] * strength
        evidence = energy @ (h / (1 + h)) - torch.log1p(h).sum(0)
        scores.append((b - 0.5 * mean) @ mean + torch.logsumexp(0.5 * evidence, 1))
    return torch.stack(scores, 1)


class SensorExperts:
    def __init__(self, state):
        self.ratio = state["ratio"]
        self.classes = state["classes"]
        self.nets = []
        for weights in state["cnns"]:
            net = noise_net()
            net.load_state_dict(weights)
            self.nets.append(net.eval())
        self.residual = residual_net()
        self.residual.load_state_dict(state["residual"])
        self.residual.eval()

    @torch.inference_mode()
    def scores(self, x, original):
        # Keep each upload independent, even when batching evaluation.
        outputs = [original[0], original[1:].mean(0)]
        outputs.extend(net(noise_input(x, k)) for k, net in enumerate(self.nets))
        outputs.append(likelihood(spectral_input(x, self.ratio), self.classes))
        outputs.append(self.residual(residual_input(x, 0)))
        return torch.stack(outputs, dim=2)

    def predict(self, x, original, policy):
        features = self.scores(x, original).double()
        logits = features @ torch.tensor(policy["coefficients"], dtype=torch.float64)
        return (
            (logits + torch.tensor(policy["bias"], dtype=torch.float64))
            .softmax(1)
            .numpy()
        )
