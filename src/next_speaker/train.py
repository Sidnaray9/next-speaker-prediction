"""Batching, training with early stopping on dev macro-F1, and evaluation."""

from __future__ import annotations

import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset

from .data import SPK2ID, Vocab
from .model import NextSpeakerModel


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Examples(Dataset):
    def __init__(self, df: pd.DataFrame, vocab: Vocab):
        self.df, self.vocab = df.reset_index(drop=True), vocab

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        return dict(history=[self.vocab.encode(t) for t in r["history_texts"]],
                    history_speakers=[SPK2ID[s] for s in r["history_speakers"]],
                    tokens=self.vocab.encode(r["text"]), speaker=SPK2ID[r["speaker"]], label=int(r["label"]))


def _pad(seqs):
    lengths = torch.tensor([len(s) for s in seqs])
    out = torch.zeros(len(seqs), int(lengths.max()), dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s)
    return out, lengths


def collate(batch):
    tokens, lengths = _pad([b["tokens"] for b in batch])
    n_hist = len(batch[0]["history"])
    hist = [_pad([b["history"][h] for b in batch]) for h in range(n_hist)]
    return dict(tokens=tokens, lengths=lengths, history_tokens=[t for t, _ in hist],
                history_lengths=[l for _, l in hist],
                history_speakers=torch.tensor([b["history_speakers"] for b in batch]),
                speaker=torch.tensor([b["speaker"] for b in batch]),
                label=torch.tensor([b["label"] for b in batch]))


def loader(df, vocab, batch_size, shuffle, seed=42):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(Examples(df, vocab), batch_size=batch_size, shuffle=shuffle, collate_fn=collate, generator=g)


def _forward(model, batch, device):
    return model(history_tokens=[t.to(device) for t in batch["history_tokens"]],
                 history_lengths=batch["history_lengths"],
                 history_speakers=batch["history_speakers"].to(device),
                 tokens=batch["tokens"].to(device), lengths=batch["lengths"],
                 speaker=batch["speaker"].to(device))


def macro_scores(y, p) -> dict:
    prec, rec, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    return dict(accuracy=accuracy_score(y, p), macro_precision=prec, macro_recall=rec, macro_f1=f1)


@torch.no_grad()
def evaluate(model, dl, device, loss_fn=None) -> dict:
    model.eval()
    ys, probs, losses = [], [], []
    for b in dl:
        logits = _forward(model, b, device)
        y = b["label"].to(device)
        if loss_fn is not None:
            losses.append(loss_fn(logits, y).item())
        ys.append(y.cpu())
        probs.append(torch.softmax(logits, 1).cpu())
    y, pr = torch.cat(ys).numpy(), torch.cat(probs).numpy()
    return dict(**macro_scores(y, pr.argmax(1)), loss=float(np.mean(losses)) if losses else np.nan,
                labels=y, predictions=pr.argmax(1), probabilities=pr)


def class_weights(train_df: pd.DataFrame, n: int = 4) -> torch.Tensor:
    """Inverse-frequency weights, so model selection on macro-F1 does not ignore the rarest speaker."""
    counts = np.bincount(train_df["label"].to_numpy(), minlength=n)
    return torch.tensor(len(train_df) / (n * np.maximum(counts, 1)), dtype=torch.float32)


def fit(splits: dict, vocab: Vocab, cfg: dict, flags: dict, device, log=print):
    """Train one configuration; keep the epoch with the best dev macro-F1."""
    seed_everything(cfg["seed"])
    model = NextSpeakerModel(len(vocab), cfg["emb_dim"], cfg["word_hidden"], cfg["ctx_hidden"], cfg["spk_dim"],
                             cfg["dropout"], **flags).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(splits["train"]).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1,
                                                       threshold=1e-4, min_lr=1e-6)
    train_dl = loader(splits["train"], vocab, cfg["batch_size"], True, cfg["seed"])
    dev_dl = loader(splits["dev"], vocab, cfg["batch_size"], False)
    best, best_state, best_epoch, stale, rows = -1.0, None, 0, 0, []
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        total = 0.0
        for b in train_dl:
            opt.zero_grad()
            loss = loss_fn(_forward(model, b, device), b["label"].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            total += loss.item()
        dev = evaluate(model, dev_dl, device, loss_fn)
        sched.step(dev["macro_f1"])
        rows.append(dict(epoch=epoch, train_loss=total / len(train_dl), dev_loss=dev["loss"],
                         dev_accuracy=dev["accuracy"], dev_macro_f1=dev["macro_f1"], lr=opt.param_groups[0]["lr"]))
        log(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rows[-1].items()))
        if dev["macro_f1"] > best + 1e-4:
            best, best_state, best_epoch, stale = dev["macro_f1"], copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
            if stale >= cfg["patience"]:
                log(f"early stop at epoch {epoch}; best epoch {best_epoch}")
                break
    model.load_state_dict(best_state)
    return model, loss_fn, pd.DataFrame(rows), best_epoch
