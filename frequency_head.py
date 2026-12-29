"""Additional spectral classifiers. All transforms are independent per recording."""

import torch
from torch import nn


def coefficients(values, ratio):
    x = values.double() * ratio.double()[None, :, None]
    n = torch.arange(178, dtype=torch.double)
    basis = torch.cos(torch.pi / 178 * (n + 0.5) * n[1:, None]) * (2 / 178) ** 0.5
    d = (x @ basis.T).transpose(1, 2)
    scale = d[:, 79:].std((1, 2), correction=0).clamp_min(0.01)
    return (d[:, :47] / scale[:, None, None]).flatten(1).float()


def classifier(size):
    return nn.Sequential(
        nn.Linear(size, 128),
        nn.BatchNorm1d(128),
        nn.GELU(),
        nn.Dropout(0.45),
        nn.Linear(128, 64),
        nn.BatchNorm1d(64),
        nn.GELU(),
        nn.Dropout(0.4),
        nn.Linear(64, 5),
    )


class FrequencyHead:
    def __init__(self, state):
        self.state = state
        self.nets = []
        for branch in state["branches"]:
            net = classifier(len(branch["mean"]))
            net.load_state_dict(branch["state"])
            self.nets.append(net.eval())

    @torch.inference_mode()
    def scores(self, x):
        z = coefficients(x, self.state["ratio"])
        result = []
        for net, b in zip(self.nets, self.state["branches"]):
            a = z[:, : len(b["mean"])]
            if "projection" in b:
                a = z[:, : len(b["projection"])] @ b["projection"]
            result.append(net(((a - b["mean"]) / b["scale"]).clamp(-6, 6)))
        g = self.state["mixture"]
        u = z @ g["projection"]
        # Cholesky factors transform each component to unit covariance.
        terms = []
        for center, precision, bias in zip(g["center"], g["precision"], g["bias"]):
            delta = u[:, None, :] - center
            energy = torch.einsum("bkd,kde->bke", delta, precision).square().sum(2)
            terms.append(torch.logsumexp(bias - 0.5 * energy, dim=1))
        result.append(torch.stack(terms, 1))
        return torch.stack(result, 2).double()

    def combine(self, x, prior, weights):
        old = torch.as_tensor(prior, dtype=torch.double).clamp_min(1e-30).log()
        logits = torch.cat([old[:, :, None], self.scores(x)], 2) @ torch.tensor(
            weights, dtype=torch.double
        )
        return logits.softmax(1).numpy()
