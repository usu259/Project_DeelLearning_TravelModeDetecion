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
    Aligned with LSTMMultiHeadAttention to allow for direct comparison:
    same forward signature (x, lengths), same pack/pad, same linear head.
    The only architectural difference is single-head vs. multi-head attention.
    """
    def __init__(self, n_feat, n_cls, hidden=96, layers=1, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        out_dim = hidden * 2

        self.attention = Attention(hidden)

        # Head identica a LSTMMultiHeadAttention
        self.head = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Dropout(dropout),
            nn.Linear(out_dim, n_cls)
        )

    def forward(self, x, lengths):
        # ── LSTM con pack/pad (identico al primo modello) ────────────
        packed   = pack_padded_sequence(x, lengths.cpu(),
                                        batch_first=True, enforce_sorted=False)
        out_p, _ = self.lstm(packed)
        out, _   = pad_packed_sequence(out_p, batch_first=True)
        # out: (B, T, 2H)

        # ── Padding mask (True = dato reale, identica al primo) ──────
        mask = (torch.arange(out.size(1), device=out.device)[None, :]
                < lengths.to(out.device)[:, None])             # (B, T)

        # ── Attention pooling single-head ────────────────────────────
        context, _ = self.attention(out, mask)                 # (B, 2H)

        # ── Classification ───────────────────────────────────────────
        return self.head(context)                             # (B, n_cls)
    

if __name__ == "__main__":
    main(TransportClassifier,
        model_name="attention_lstm",
        data_dir="data",
        out_dir="outputs")