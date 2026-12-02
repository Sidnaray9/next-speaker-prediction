"""AMI Meeting Corpus: download, word parsing, turn building and next-speaker examples."""

from __future__ import annotations

import io
import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

AMI_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
SPEAKERS = ["A", "B", "C", "D"]
SPK2ID = {s: i for i, s in enumerate(SPEAKERS)}
WORDS_FILE = re.compile(r"([A-Z]{2}\d{4}[a-z])\.([A-Z])\.words\.xml$")


def download(dest: Path) -> Path:
    """Fetch and unzip the AMI manual annotations once (about 20 MB)."""
    dest.mkdir(parents=True, exist_ok=True)
    if not any(dest.rglob("*.words.xml")):
        with urllib.request.urlopen(AMI_URL, timeout=300) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(dest)
    return dest


def read_words(root: Path) -> pd.DataFrame:
    """One row per transcribed word: meeting, speaker letter, start, end, text."""
    rows = []
    for path in sorted(root.rglob("*.words.xml")):
        m = WORDS_FILE.search(path.name)
        if not m:
            continue
        meeting, speaker = m.groups()
        for el in ET.parse(path).getroot().iter():
            if el.tag.rsplit("}", 1)[-1].lower() != "w":
                continue
            start, end = el.get("starttime") or el.get("startTime"), el.get("endtime") or el.get("endTime")
            text = (el.text or "").strip()
            if start and end and text:
                rows.append((meeting, speaker, float(start), float(end), text))
    return pd.DataFrame(rows, columns=["meeting", "speaker", "start", "end", "text"])


def build_turns(words: pd.DataFrame, max_gap: float = 0.5) -> pd.DataFrame:
    """Merge consecutive words by the same speaker into one turn unless the pause
    between them is longer than max_gap seconds."""
    w = words.sort_values(["meeting", "start", "end"], kind="stable").reset_index(drop=True)
    prev_end = w.groupby("meeting")["end"].shift()
    new_turn = (w["meeting"] != w["meeting"].shift()) | (w["speaker"] != w["speaker"].shift()) \
        | ((w["start"] - prev_end) > max_gap)
    w["turn"] = new_turn.cumsum()
    turns = w.groupby("turn").agg(meeting=("meeting", "first"), speaker=("speaker", "first"),
                                  start=("start", "first"), end=("end", "last"), text=("text", " ".join))
    return turns.sort_values(["meeting", "start", "end"], kind="stable").reset_index(drop=True)


def four_speaker_meetings(turns: pd.DataFrame) -> pd.DataFrame:
    keep = turns.groupby("meeting")["speaker"].agg(lambda s: set(s) == set(SPEAKERS))
    return turns[turns["meeting"].isin(keep[keep].index)].reset_index(drop=True)


def build_examples(turns: pd.DataFrame, history: int = 8) -> pd.DataFrame:
    """For every turn i with `history` turns before it and one after it: the
    history texts and speakers, the current turn, and the next speaker as label."""
    rows = []
    for meeting, m in turns.groupby("meeting", sort=True):
        m = m.sort_values("start", kind="stable")
        spk, txt = m["speaker"].tolist(), m["text"].tolist()
        for i in range(history, len(m) - 1):
            rows.append(dict(meeting=meeting, speaker=spk[i], text=txt[i],
                             history_speakers=spk[i - history:i], history_texts=txt[i - history:i],
                             next_speaker=spk[i + 1], label=SPK2ID[spk[i + 1]]))
    return pd.DataFrame(rows)


def split_by_meeting(examples: pd.DataFrame, seed: int = 42, train: float = 0.8, dev: float = 0.1):
    """Shuffle meetings and split 80/10/10, so no meeting appears in two splits."""
    meetings = np.array(sorted(examples["meeting"].unique()))
    np.random.default_rng(seed).shuffle(meetings)
    a, b = int(train * len(meetings)), int((train + dev) * len(meetings))
    parts = {"train": meetings[:a], "dev": meetings[a:b], "test": meetings[b:]}
    return {k: examples[examples["meeting"].isin(v)].reset_index(drop=True) for k, v in parts.items()}


def tokenize(text: str) -> list:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", str(text).lower())).split()


class Vocab:
    """Word ids from the training split; words seen fewer than min_count times map to <unk>."""

    PAD, UNK = 0, 1

    def __init__(self, train: pd.DataFrame, min_count: int = 2):
        counts = Counter()
        for text, hist in zip(train["text"], train["history_texts"]):
            counts.update(tokenize(text))
            for h in hist:
                counts.update(tokenize(h))
        self.itos = ["<pad>", "<unk>"] + sorted(w for w, c in counts.items() if c >= min_count)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, text: str) -> list:
        return [self.stoi.get(t, self.UNK) for t in tokenize(text)] or [self.UNK]
