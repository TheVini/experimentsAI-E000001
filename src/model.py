import math
import torch
import torch.nn as nn


class TropicalLinear(nn.Module):
    """Max-plus layer: y_j = max_i (x_i + W_ji) + b_j.

    Ops per example: in*out additions and in*out comparisons (2*in*out), the same count as a
    dense layer's in*out multiplies + in*out accumulations.
    """

    def __init__(self, d_in, d_out, init_mult=1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(d_out, d_in) * (init_mult / math.sqrt(d_in)))
        self.bias = nn.Parameter(torch.zeros(d_out))

    def forward(self, x):                                   # x: (B, d_in)
        return (x.unsqueeze(1) + self.weight.unsqueeze(0)).amax(dim=2) + self.bias


class DenseLinear(nn.Linear):
    def __init__(self, d_in, d_out, init_mult=1.0):
        super().__init__(d_in, d_out)
        nn.init.normal_(self.weight, std=init_mult / math.sqrt(d_in))
        nn.init.zeros_(self.bias)


def head_layer(kind, d_in, d_out, init_mult, norm):
    layers = [TropicalLinear(d_in, d_out, init_mult) if kind == "tropical" else DenseLinear(d_in, d_out, init_mult)]
    if norm:
        layers.append(nn.BatchNorm1d(d_out))
    if kind == "dense":
        layers.append(nn.ReLU(inplace=True))     # max-plus is already non-linear
    return nn.Sequential(*layers)


ARMS = {  # (kind of head layer 1, kind of head layer 2, batch norm in head)
    "dense": ("dense", "dense", True),
    "tropical": ("tropical", "tropical", True),
    "tropical_nonorm": ("tropical", "tropical", False),
    "hybrid": ("tropical", "dense", True),
}


def conv_block(cin, cout, pool):
    layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return layers


class Net(nn.Module):
    """Shared conv trunk (identical across arms) + swappable 2-layer head + linear classifier."""

    def __init__(self, arm, init_mult=1.0, width=256):
        super().__init__()
        k1, k2, norm = ARMS[arm]
        self.trunk = nn.Sequential(
            *conv_block(3, 64, False), *conv_block(64, 64, True),
            *conv_block(64, 128, True), *conv_block(128, 128, True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.head = nn.Sequential(head_layer(k1, 128, width, init_mult, norm),
                                  head_layer(k2, width, width, init_mult, norm))
        self.classifier = nn.Linear(width, 10)

    def forward(self, x):
        return self.classifier(self.head(self.trunk(x)))


def head_ops_per_example(width=256):
    """Counted ops of the two swappable layers (identical for every arm by construction)."""
    return 2 * 128 * width + 2 * width * width
