"""CPU tests on a synthetic 4-person meeting (no download)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from next_speaker import analysis, data, train  # noqa: E402
from next_speaker.model import NextSpeakerModel  # noqa: E402


def synthetic_words(n_meetings=6, n_turns=60, seed=0):
    """Speakers rotate A, B, A, C, A, D... with words 0.2 s apart and 1 s pauses between turns."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_meetings):
        t = 0.0
        for k in range(n_turns):
            spk = "A" if k % 2 == 0 else "BCD"[(k // 2) % 3]
            for w in range(int(rng.integers(1, 4))):
                rows.append((f"XX{m:04d}a", spk, t, t + 0.15, f"word{rng.integers(0, 5)}"))
                t += 0.2
            t += 1.0
    return pd.DataFrame(rows, columns=["meeting", "speaker", "start", "end", "text"])


def test_turns_merge_by_gap():
    w = pd.DataFrame([("M", "A", 0.0, 0.1, "hi"), ("M", "A", 0.3, 0.4, "there"), ("M", "A", 2.0, 2.1, "again"),
                      ("M", "B", 2.2, 2.3, "yes")], columns=["meeting", "speaker", "start", "end", "text"])
    t = data.build_turns(w, max_gap=0.5)
    assert t["text"].tolist() == ["hi there", "again", "yes"]
    assert t["speaker"].tolist() == ["A", "A", "B"]


def test_examples_and_split():
    turns = data.four_speaker_meetings(data.build_turns(synthetic_words(), 0.5))
    ex = data.build_examples(turns, history=8)
    assert len(ex) == 6 * (60 - 8 - 1)
    first = ex.iloc[0]
    assert len(first["history_speakers"]) == 8 and first["next_speaker"] == turns.iloc[9]["speaker"]
    s = data.split_by_meeting(ex, seed=42)
    assert sum(len(v) for v in s.values()) == len(ex)
    assert not set(s["train"]["meeting"]) & set(s["test"]["meeting"])


def test_model_shapes_for_every_ablation():
    for flags in [dict(), dict(use_history=False, use_history_speaker=False),
                  dict(use_history_speaker=False, use_current_speaker=False),
                  dict(use_history=False, use_history_speaker=False, use_current_speaker=False)]:
        m = NextSpeakerModel(vocab_size=20, emb_dim=8, word_hidden=8, ctx_hidden=8, spk_dim=4, **flags)
        toks = [torch.randint(1, 20, (3, 5)) for _ in range(8)]
        lens = [torch.tensor([5, 3, 1])] * 8
        out = m(toks, lens, torch.randint(0, 4, (3, 8)), torch.randint(1, 20, (3, 4)), torch.tensor([4, 2, 1]),
                torch.tensor([0, 1, 2]))
        assert out.shape == (3, 4)


def test_training_learns_rotation_and_baselines_run():
    turns = data.four_speaker_meetings(data.build_turns(synthetic_words(n_meetings=10), 0.5))
    s = data.split_by_meeting(data.build_examples(turns, 8), seed=1, train=0.6, dev=0.2)
    vocab = data.Vocab(s["train"], 1)
    cfg = dict(seed=0, emb_dim=16, word_hidden=16, ctx_hidden=16, spk_dim=8, dropout=0.0, lr=1e-2,
               weight_decay=0.0, batch_size=32, max_epochs=8, patience=8, grad_clip=1.0)
    model, loss_fn, hist, best = train.fit(s, vocab, cfg, {}, torch.device("cpu"), log=lambda *_: None)
    res = train.evaluate(model, train.loader(s["test"], vocab, 64, False), torch.device("cpu"))
    assert res["accuracy"] > 0.9   # the rotation is fully predictable from speaker history
    b = analysis.baselines(s["train"], s["test"]).set_index("system")
    assert b.loc["previous speaker speaks again", "accuracy"] > 0.4
    sl = analysis.slices(s["test"], res["predictions"], res["probabilities"])
    assert "speaker changes" in sl["transition"]
