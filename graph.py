"""Three-relation semantic graph predictor; all observed edges are train-only.

Inspired by the multi-graph design in https://arxiv.org/abs/2002.08575.
This smaller network and its loss are project-specific, not a paper reproduction.
"""
import torch
from torch import nn
from torch.nn import functional as F


def symmetric_normalize(matrix):
    matrix = matrix.clone()
    matrix.fill_diagonal_(0)
    degree = matrix.sum(1).clamp_min(1).rsqrt()
    return degree[:, None] * matrix * degree[None, :]


def training_graphs(x, y):
    xs = x / x.sum(1, keepdim=True).clamp_min(1).sqrt()
    ys = y / y.sum(1, keepdim=True).clamp_min(1).sqrt()
    ss = symmetric_normalize(xs.T @ xs)
    hh = symmetric_normalize(ys.T @ ys)
    sh = xs.T @ ys
    sh = sh / (
        sh.sum(1).clamp_min(1).sqrt()[:, None] * sh.sum(0).clamp_min(1).sqrt()[None, :]
    )
    return ss, hh, sh


class MultiViewPrescription(nn.Module):
    def __init__(self, symptoms, herbs, graphs, cooccurrence=True, width=96):
        super().__init__()
        self.cooccurrence = cooccurrence
        self.register_buffer("symptoms", F.normalize(symptoms, dim=1))
        self.register_buffer("herbs", F.normalize(herbs, dim=1))
        for name, value in zip(["ss", "hh", "sh"], graphs):
            self.register_buffer(name, value)
        self.s_ids = nn.Parameter(torch.randn(len(symptoms), 32) * 0.05)
        self.h_ids = nn.Parameter(torch.randn(len(herbs), 32) * 0.05)
        self.s_encoder = nn.Sequential(
            nn.Linear(symptoms.shape[1] + 32, width), nn.GELU(), nn.LayerNorm(width)
        )
        self.h_encoder = nn.Sequential(
            nn.Linear(herbs.shape[1] + 32, width), nn.GELU(), nn.LayerNorm(width)
        )
        self.s_message = nn.ModuleList([nn.Linear(2 * width, width) for _ in range(2)])
        self.h_message = nn.ModuleList([nn.Linear(2 * width, width) for _ in range(2)])
        self.s_norm = nn.ModuleList([nn.LayerNorm(width) for _ in range(2)])
        self.h_norm = nn.ModuleList([nn.LayerNorm(width) for _ in range(2)])
        self.pool = nn.Sequential(
            nn.Linear(2 * width + 1, 192),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(192, width),
        )
        self.head = nn.Linear(width, len(herbs), bias=False)
        self.direct = nn.Linear(len(symptoms), len(herbs), bias=False)
        nn.init.zeros_(self.direct.weight)
        self.bias = nn.Parameter(torch.zeros(len(herbs)))
        self.dropout = nn.Dropout(0.15)

    def forward(self, x):
        symptom = self.s_encoder(torch.cat((self.symptoms, self.s_ids), 1))
        herb = self.h_encoder(torch.cat((self.herbs, self.h_ids), 1))
        for sp, hp, sn, hn in zip(
            self.s_message, self.h_message, self.s_norm, self.h_norm
        ):
            self_s = self.ss @ symptom if self.cooccurrence else symptom
            self_h = self.hh @ herb if self.cooccurrence else herb
            s_next = sn(
                symptom
                + 0.5 * self.dropout(F.gelu(sp(torch.cat((self_s, self.sh @ herb), 1))))
            )
            h_next = hn(
                herb
                + 0.5
                * self.dropout(F.gelu(hp(torch.cat((self_h, self.sh.T @ symptom), 1))))
            )
            symptom, herb = s_next, h_next
        count = x.sum(1, keepdim=True).clamp_min(1)
        q = self.pool(
            torch.cat((x @ symptom / count, x @ symptom / count.sqrt(), count.log()), 1)
        )
        return (
            self.head(q)
            + q @ herb.T / (herb.shape[1] ** 0.5)
            + self.direct(x / count.sqrt())
            + self.bias
        )
