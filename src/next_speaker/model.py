"""Hierarchical BiLSTM for next-speaker prediction, with switches for the ablations."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class UtteranceEncoder(nn.Module):
    """Word embeddings -> BiLSTM -> [last forward state; last backward state]."""

    def __init__(self, vocab_size: int, emb_dim: int, hidden: int, dropout: float):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.out_dim = 2 * hidden

    def forward(self, tokens, lengths):
        packed = pack_padded_sequence(self.emb(tokens), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return self.drop(torch.cat([h[0], h[1]], dim=1))


class NextSpeakerModel(nn.Module):
    """
    Level 1: each of the last H turns and the current turn is encoded by a shared
             utterance BiLSTM; history turns are tagged with a speaker embedding.
    Level 2: a context BiLSTM reads the sequence of turn vectors.
    Output:  the context vector, optionally joined with the current speaker's
             embedding, goes through a small MLP to 4 speaker logits.

    use_history=False      -> only the current turn enters the context LSTM
    use_history_speaker    -> tag history turns with who said them
    use_current_speaker    -> give the classifier the current speaker
    """

    def __init__(self, vocab_size: int, emb_dim=128, word_hidden=128, ctx_hidden=128, spk_dim=16, dropout=0.3,
                 n_speakers=4, use_history=True, use_history_speaker=True, use_current_speaker=True):
        super().__init__()
        self.use_history, self.use_history_speaker, self.use_current_speaker = \
            use_history, use_history_speaker, use_current_speaker
        self.utt = UtteranceEncoder(vocab_size, emb_dim, word_hidden, dropout)
        self.hist_spk = nn.Embedding(n_speakers, spk_dim) if use_history_speaker else None
        turn_dim = self.utt.out_dim + (spk_dim if use_history_speaker else 0)
        self.ctx = nn.LSTM(turn_dim, ctx_hidden, batch_first=True, bidirectional=True)
        self.cur_spk = nn.Embedding(n_speakers, spk_dim) if use_current_speaker else None
        self.drop = nn.Dropout(dropout)
        clf_in = 2 * ctx_hidden + (spk_dim if use_current_speaker else 0)
        self.clf = nn.Sequential(nn.Linear(clf_in, ctx_hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(ctx_hidden, n_speakers))

    def forward(self, history_tokens, history_lengths, history_speakers, tokens, lengths, speaker):
        current = self.utt(tokens, lengths)
        if self.use_history_speaker:
            # the current turn's speaker goes to the classifier, so its slot here is zeros
            current = torch.cat([current, current.new_zeros(current.size(0), self.hist_spk.embedding_dim)], 1)
        turns = []
        if self.use_history:
            for h, (tok, ln) in enumerate(zip(history_tokens, history_lengths)):
                v = self.utt(tok, ln)
                if self.use_history_speaker:
                    v = torch.cat([v, self.hist_spk(history_speakers[:, h])], 1)
                turns.append(v)
        seq = torch.stack(turns + [current], dim=1)
        _, (h, _) = self.ctx(seq)
        ctx = self.drop(torch.cat([h[0], h[1]], dim=1))
        if self.use_current_speaker:
            ctx = torch.cat([ctx, self.cur_spk(speaker)], 1)
        return self.clf(ctx)
