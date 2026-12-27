"""Train the graph branch or replay V72 fusion with local tensors."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from graph import MultiViewPrescription, training_graphs


def normalize(p):
    return p / p.sum(1, keepdim=True).clamp_min(1e-12)


def calibrate(anchor, residual):
    return 0.85 * normalize(anchor.clamp_min(1e-12)) + 0.15 * normalize(
        residual.clamp_min(1e-12).pow(1 / 0.65)
    )


def combine(base, graph, counts):
    if base.shape != graph.shape or base.ndim != 2 or counts.shape != (len(base),):
        raise ValueError("Expected two [N,H] matrices and N counts")
    weight = 0.25 * (counts[:, None] >= 2).float()
    return (1 - weight) * base + weight * graph


def rank(scores):
    if scores.ndim != 2 or scores.shape[1] < 5 or not torch.isfinite(scores).all():
        raise ValueError("Invalid score matrix")
    return np.argsort(-scores.detach().cpu().numpy(), axis=1, kind="stable")[:, :5]


def f1(scores, y):
    if y.shape != scores.shape:
        raise ValueError("Label shape mismatch")
    labels = y.detach().cpu().numpy()
    return (
        2
        * np.take_along_axis(labels, rank(scores), axis=1).sum(1)
        / (5 + labels.sum(1))
    )


@torch.inference_mode()
def predict(model, query):
    model.eval()
    unique, inv = torch.unique(query.cpu(), dim=0, return_inverse=True)
    return normalize(
        torch.cat([model(batch).sigmoid() for batch in unique.split(512)])
    )[inv]


def train_graph(x, y, symptoms, herbs, query, epochs=(15, 25), seeds=(2067, 2068)):
    """CPU implementation. All graph edges come from x,y of the training fold."""
    weights = 1 / (5 + y.sum(1))
    weights /= weights.mean()
    features = training_graphs(x, y)
    parts = []
    for seed in seeds:
        torch.manual_seed(seed)
        net = MultiViewPrescription(symptoms, herbs, features)
        with torch.no_grad():
            freq = (y * weights[:, None]).sum(0) / weights.sum()
            net.bias.copy_(torch.logit(freq.clamp(0.0001, 0.999)))
        opt = torch.optim.AdamW(net.parameters(), lr=0.0006, weight_decay=0.005)
        rng = np.random.default_rng(seed)
        for epoch in range(1, max(epochs) + 1):
            net.train()
            for rows in np.array_split(
                rng.permutation(len(x)), range(256, len(x), 256)
            ):
                logits = net(x[rows])
                loss = (
                    F.binary_cross_entropy_with_logits(
                        logits, y[rows], reduction="none"
                    ).mean(1)
                    * weights[rows]
                ).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Loss diverged")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
                opt.step()
            if epoch in epochs:
                parts.append(predict(net, query))
    return torch.stack(parts).mean(0)


def export(ids, scores, path):
    if len(set(ids)) != len(ids) or len(ids) != len(scores):
        raise ValueError("Invalid IDs")
    order = rank(scores)
    with path.open("x", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["user_id", "item_ids"])
        for uid, items in zip(ids, order):
            writer.writerow([uid, json.dumps(items.tolist(), separators=(",", ":"))])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    with np.load(args.inputs, allow_pickle=False) as data:

        def tensor(k):
            return torch.from_numpy(data[k]).float()

        base = (
            tensor("base")
            if "base" in data
            else calibrate(tensor("anchor"), tensor("residual"))
        )
        if "graph" in data:
            graph = tensor("graph")
            counts = tensor("counts")
        else:
            q = tensor("query")
            counts = q.sum(1)
            graph = train_graph(
                tensor("x"), tensor("y"), tensor("symptoms"), tensor("herbs"), q
            )
        scores = combine(base, graph, counts)
        export(data["ids"].tolist(), scores, args.output)
        if "truth" in data:
            print("F1@5", f1(scores, tensor("truth")).mean())


if __name__ == "__main__":
    main()
