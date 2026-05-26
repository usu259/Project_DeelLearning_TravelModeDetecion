
import math
import torch
import torch.nn as nn
from training_evaluation import main

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=256, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])



class Transformer(nn.Module):
    """
    Transformer encoder for trajectory classification.
    Aligned with LSTMMultiHeadAttention to allow for direct comparison:
    - same forward signature (x, lengths) — the dataloader remains the same
    - mask constructed internally from lengths (convention: True = real data)
    - right-padding (as in pack_padded_sequence)
    - identical linear classification head
    The only architectural difference remains:
    multi-layer self-attention (here) vs. BiLSTM + multi-head attention pooling.

    """
    def __init__(self, n_features, n_classes,
                 d_model=128, n_heads=8, n_layers=4,
                 d_ff=256, dropout=0.1, max_len=256):
        super().__init__()
        # raw data projection to tranformer dim.
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_enc    = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model         = d_model,
            nhead           = n_heads,
            dim_feedforward = d_ff,
            dropout         = dropout,
            batch_first     = True,
            norm_first      = True, 
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x, lengths):
        # x: (B, T, F) — già paddato a destra dal dataloader, come LSTMMultiHeadAttention
        # lengths: (B,) — lunghezze reali

        # ── Padding mask (True = dato reale, identica al primo modello) ──────
        T = x.size(1)
        valid_mask = (torch.arange(T, device=x.device)[None, :]
                      < lengths.to(x.device)[:, None])         # (B, T)

        key_padding_mask = ~valid_mask                          # (B, T)

        # ── Embedding + positional encoding ──────────────────────────────────
        x = self.pos_enc(self.input_proj(x))                    # (B, T, D)

        # ── Transformer encoder ──────────────────────────────────────────────
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)  # (B, T, D)

        # ── Mean pooling sui timestep validi ─────────────────────────────────
        valid = valid_mask.unsqueeze(-1).float()                # (B, T, 1)
        x = (x * valid).sum(1) / valid.sum(1).clamp(min=1)      # (B, D)

        # ── Classification ───────────────────────────────────────────────────
        return self.head(x)           
    
if __name__ == "__main__":
    main(Transformer,model_name="transformer",
         data_dir="data",
         out_dir="outputs")                          # (B, n_cls)