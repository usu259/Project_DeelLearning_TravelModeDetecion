from training_evaluation import main
import torch
import torch.nn as nn
import torch.nn.functional as F
from training_evaluation import main
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

class LSTMMultiHeadAttention(nn.Module):
    """
    BiLSTM with multi-head attention pooling.

    Each head learns which timesteps to focus on independently of the others,
    allowing the model to simultaneously capture patterns at different scales
    (e.g., acceleration spikes at a stop, regular cadence of stops over multiple minutes).
    """
    def __init__(self, n_feat, n_cls, hidden=96, layers=1,
                 dropout=0.3, n_heads=4):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        out_dim      = hidden * 2                              # 96*2 = 192
        self.n_heads = n_heads

        # H scalar scores for each timestep (one per head)
        self.attn = nn.Linear(out_dim, n_heads, bias=False)   # (192 → H)

        # Projection: H concatenated context vectors → a single vector
        # H*192 = 768 (with H=4) → 192
        self.proj = nn.Linear(n_heads * out_dim, out_dim)

        # Classification head (identical to the other models)
        self.head = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Dropout(dropout),
            nn.Linear(out_dim, n_cls)
        )

    def forward(self, x, lengths):
        # ── LSTM ─────────────────────────────────────────────────────
        packed   = pack_padded_sequence(x, lengths.cpu(),
                                        batch_first=True, enforce_sorted=False)
        out_p, _ = self.lstm(packed)
        out, _   = pad_packed_sequence(out_p, batch_first=True)
        # out: (B, T, 192) — hidden state for each timestep

        # ── Padding mask ─────────────────────────────────────────
        # True where there is real data, False on padding
        mask = (torch.arange(out.size(1), device=out.device)[None, :]
                < lengths.to(out.device)[:, None])             # (B, T)

        # ── Scoring: H independent scores for each timestep ──────────
        scores = self.attn(out)                                # (B, T, H)
        # expand the mask from (B, T) to (B, T, H) to cover all heads
        mask_h = mask.unsqueeze(-1).expand_as(scores)          # (B, T, H)
        scores = scores.masked_fill(~mask_h, float('-inf'))    # padding → p≈0 after softmax
        weights = F.softmax(scores, dim=1)                     # (B, T, H) — sums to 1 along T

        # ── Aggregation: weighted sum for each head ────────────────
        # einsum 'bth,btd->bhd':
        #   for each (batch b, head h, dimension d):
        #   result = sum_t( weights[b,t,h] * out[b,t,d] )
        pooled = torch.einsum("bth,btd->bhd", weights, out)   # (B, H, 192)
        pooled = pooled.reshape(pooled.size(0), -1)            # (B, H*192)

        # ── Projection + classification ─────────────────────────────
        pooled = self.proj(pooled)                             # (B, 192)
        return self.head(pooled)                               # (B, n_cls)

if __name__ == "__main__":
    main(LSTMMultiHeadAttention, "LSTM-MHA_ver4",
         data_dir="data",
         out_dir="outputs")