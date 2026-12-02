"""Rule baselines and error slices."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import SPK2ID, tokenize
from .train import macro_scores


def baselines(train: pd.DataFrame, test: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    y = test["label"].to_numpy()
    preds = {
        "random": np.random.default_rng(seed).integers(0, 4, len(test)),
        "majority speaker": np.full(len(test), int(train["label"].mode().iloc[0])),
        "current speaker continues": test["speaker"].map(SPK2ID).to_numpy(),
        "previous speaker speaks again": np.array([SPK2ID[h[-1]] for h in test["history_speakers"]]),
    }
    return pd.DataFrame([dict(system=k, **macro_scores(y, p)) for k, p in preds.items()])


QUESTION_OPENERS = {"who", "what", "when", "where", "why", "how", "is", "are", "do", "does", "did", "can",
                    "could", "would", "will", "should"}
BACKCHANNELS = {"yes", "yeah", "yep", "okay", "ok", "right", "sure", "mhm", "mm", "uh", "huh", "exactly"}


def slices(test: pd.DataFrame, predictions: np.ndarray, probabilities: np.ndarray) -> dict:
    """Accuracy broken down by the kind of context the model sees."""
    t = test.copy()
    t["correct"] = t["label"].to_numpy() == predictions
    t["confidence"] = probabilities.max(1)
    toks = t["text"].map(tokenize)
    t["transition"] = np.where(t["speaker"] == t["next_speaker"], "same speaker continues", "speaker changes")
    t["length"] = pd.cut(toks.map(len), [0, 3, 8, 20, np.inf],
                         labels=["1 to 3 words", "4 to 8", "9 to 20", "over 20"])
    t["question_like"] = [str(x).strip().endswith("?") or (bool(k) and k[0] in QUESTION_OPENERS)
                          for x, k in zip(t["text"], toks)]
    t["backchannel_like"] = [len(k) <= 4 and any(w in BACKCHANNELS for w in k) for k in toks]
    t["speakers_in_history"] = t["history_speakers"].map(lambda h: len(set(h)))
    out = {}
    for col in ["transition", "length", "question_like", "backchannel_like", "speakers_in_history"]:
        g = t.groupby(col, observed=True)["correct"].agg(["size", "mean"])
        out[col] = {str(k): {"examples": int(r["size"]), "accuracy": round(float(r["mean"]), 4)} for k, r in g.iterrows()}
    out["confidence"] = {str(k): round(float(v), 4) for k, v in t.groupby("correct")["confidence"].mean().items()}
    return out
