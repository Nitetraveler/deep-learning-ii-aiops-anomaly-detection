#!/usr/bin/env python3
"""Transformer encoder classifier for log sessions."""
import json

import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset

from common import PAD, VOCAB, fit, load_sessions, set_seed

MAXLEN = 48


def encode(seqs):
    X = torch.full(
        (len(seqs), MAXLEN), PAD, dtype=torch.long
    )

    for i, s in enumerate(seqs):
        s = list(s)[:MAXLEN]
        X[i, :len(s)] = torch.tensor(s, dtype=torch.long)

    return X


class LogTransformer(nn.Module):
    def __init__(self, vocab=VOCAB, d_model=32, nhead=4,
                 layers=2, maxlen=MAXLEN, n_classes=2,
                 dropout=0.1):
        super().__init__()

        self.tok = nn.Embedding(
            vocab, d_model, padding_idx=PAD
        )

        self.pos = nn.Embedding(maxlen, d_model)

        layer = nn.TransformerEncoderLayer(
            d_model, nhead,
            dim_feedforward=64,
            dropout=dropout,
            batch_first=True,
        )

        self.enc = nn.TransformerEncoder(
            layer, layers,
            enable_nested_tensor=False,
        )

        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x):
        pad_mask = x.eq(PAD)

        pos = torch.arange(
            x.size(1), device=x.device
        ).unsqueeze(0)

        h = self.tok(x) + self.pos(pos)

        h = self.enc(
            h, src_key_padding_mask=pad_mask
        )

        keep = (~pad_mask).unsqueeze(-1).float()

        pooled = (
            (h * keep).sum(1)
            / keep.sum(1).clamp(min=1.0)
        )

        return self.head(pooled)


def main():
    set_seed(42)

    tr, va, te = load_sessions()

    Xtr, Xva, Xte = (
        encode(d.seq) for d in (tr, va, te)
    )

    ytr, yva, yte = (
        torch.tensor(d.label.values, dtype=torch.long)
        for d in (tr, va, te)
    )

    n_pos = int(ytr.sum())
    n_neg = int((ytr == 0).sum())

    weights = torch.tensor([1.0, n_neg / n_pos])

    print(
        f"train sessions: {len(tr)} ({n_pos} anomalous) "
        f"-> class weights {weights.tolist()}"
    )

    model = LogTransformer()

    print(
        f"Transformer parameters: "
        f"{sum(p.numel() for p in model.parameters())}"
    )

    history = fit(
        model,
        DataLoader(
            TensorDataset(Xtr, ytr),
            batch_size=64, shuffle=True,
        ),
        DataLoader(
            TensorDataset(Xva, yva),
            batch_size=512,
        ),
        nn.CrossEntropyLoss(weight=weights),
        epochs=25, lr=1e-3, patience=5,
        clip=1.0, weight_decay=1e-4,
    )

    torch.save(
        model.state_dict(),
        "models/log_transformer.pt"
    )

    json.dump(
        history,
        open("reports/transformer_history.json", "w"),
        indent=2,
    )

    model.eval()

    with torch.no_grad():
        logits = model(Xte)
        Lmax = int((Xte != PAD).sum(1).max())

        diff = float(
            (model(Xte[:, :Lmax]) - logits).abs().max()
        )

        probabilities = logits.softmax(1)[:, 1].numpy()

    pred = logits.argmax(1).numpy()

    p, r, f, _ = precision_recall_fscore_support(
        yte.numpy(), pred,
        average="binary", zero_division=0,
    )

    te = te.assign(
        pred=pred,
        anomaly_probability=probabilities,
    )

    by_kind = (
        te[te.label == 1]
        .groupby("kind")["pred"]
        .mean().round(3).to_dict()
    )

    print(
        f"\nmask invariance: longest test session={Lmax}, "
        f"max |logit diff| (48 vs {Lmax} tokens) = {diff:.2e}"
    )

    print(f"TEST  precision={p:.3f} recall={r:.3f} f1={f:.3f}")
    print("recall by anomaly kind:", by_kind)

    dl = json.load(open("reports/deeplog.json"))

    print(f"\n{'model':<22}{'labels needed':>14}{'precision':>10}{'recall':>8}{'f1':>7}")

    name = "DeepLog (LSTM, k=" + str(dl["k"]) + ")"

    print(
        f"{name:<22}{'no':>14}"
        f"{dl['precision']:>10.3f}"
        f"{dl['recall']:>8.3f}{dl['f1']:>7.3f}"
    )

    print(
        f"{'Transformer encoder':<22}{'yes':>14}"
        f"{p:>10.3f}{r:>8.3f}{f:>7.3f}"
    )

    json.dump({
        "precision": p,
        "recall": r,
        "f1": f,
        "recall_by_kind": by_kind,
        "mask_invariance_max_diff": diff,
    }, open("reports/transformer.json", "w"), indent=2)

    te[[
        "session_id", "label", "kind",
        "pred", "anomaly_probability"
    ]].to_csv(
        "reports/transformer_predictions.csv",
        index=False,
    )


if __name__ == "__main__":
    main()
