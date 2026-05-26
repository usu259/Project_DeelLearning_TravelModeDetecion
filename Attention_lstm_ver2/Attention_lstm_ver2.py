import os
import sys

# Ensure project root is on sys.path so we can import sibling modules
_proj_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
if _proj_root not in sys.path:
    sys.path.insert(0, _proj_root)

from training_evaluation import main
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import matplotlib
matplotlib.use("Agg")


class Attention(nn.Module):
    """
    Single-head attention pooling.
    """
    def __init__(self, hidden_dim):
        super().__init__()
        self.score = nn.Linear(hidden_dim * 2, 1, bias=False)

    def forward(self, lstm_out, mask):
        # lstm_out: (B, T, 2H), mask: (B, T) con True = reale
        scores  = self.score(lstm_out).squeeze(-1)             # (B, T)
        scores  = scores.masked_fill(~mask, float("-inf"))     # padding → -inf
        weights = torch.softmax(scores, dim=-1)                # (B, T)
        context = (weights.unsqueeze(-1) * lstm_out).sum(1)    # (B, 2H)
        return context, weights


class TransportClassifier(nn.Module):
    """
    BiLSTM + single-head attention pooling.

    Changes vs. previous version:
      * Explicit input dropout (was missing).
      * Explicit LSTM-output dropout (the previous `dropout=0.3` arg
        on a 1-layer nn.LSTM was a no-op — only applies between layers).
      * Separate dropout rates exposed so we can sweep them independently.
    """
    def __init__(self, n_feat, n_cls,
                 hidden=96, layers=1,
                 input_dropout=0.1,      # NEW: on raw features
                 lstm_dropout=0.3,       # NEW: on LSTM outputs (was the broken arg)
                 head_dropout=0.3,       # head dropout, as before
                 inter_layer_dropout=0.0 # only meaningful when layers>1
                 ):
        super().__init__()

        self.input_drop = nn.Dropout(input_dropout)

        self.lstm = nn.LSTM(
            n_feat, hidden, layers,
            batch_first=True, bidirectional=True,
            # nn.LSTM's `dropout` arg only applies *between* layers,
            # so it's only useful when layers > 1. Wire it through cleanly.
            dropout=inter_layer_dropout if layers > 1 else 0.0,
        )
        out_dim = hidden * 2

        # Output dropout applied to LSTM outputs before attention.
        # This is the highest-leverage dropout for a 1-layer BiLSTM.
        self.lstm_out_drop = nn.Dropout(lstm_dropout)

        self.attention = Attention(hidden)

        self.head = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Dropout(head_dropout),
            nn.Linear(out_dim, n_cls),
        )

    def forward(self, x, lengths):
        # ── Input dropout on raw features ─────────────────────────────
        x = self.input_drop(x)

        # ── LSTM with pack/pad ────────────────────────────────────────
        packed   = pack_padded_sequence(x, lengths.cpu(),
                                        batch_first=True, enforce_sorted=False)
        out_p, _ = self.lstm(packed)
        out, _   = pad_packed_sequence(out_p, batch_first=True)
        # out: (B, T, 2H)

        # ── Output dropout on LSTM hidden states ──────────────────────
        out = self.lstm_out_drop(out)

        # ── Padding mask (True = real timestep) ───────────────────────
        mask = (torch.arange(out.size(1), device=out.device)[None, :]
                < lengths.to(out.device)[:, None])             # (B, T)

        # ── Attention pooling ─────────────────────────────────────────
        context, _ = self.attention(out, mask)                 # (B, 2H)

        # ── Classification head ───────────────────────────────────────
        return self.head(context)                              # (B, n_cls)


if __name__ == "__main__":
    # Point to the prebuilt data in the original Attention_lstm folder
    data_path = os.path.join(_proj_root, "models_Stride", "Attention_lstm", "data")
    out_path = os.path.join(os.path.dirname(__file__), "outputs")

    main(
        TransportClassifier,
        model_name="attention_lstm_v2",
        data_dir=data_path,
        out_dir=out_path,
        # Slightly more epochs + more patience to survive noisy folds.
        epochs=60,
        patience=12,
        # Keep batch_size and lr at defaults for the first baseline run.
    )