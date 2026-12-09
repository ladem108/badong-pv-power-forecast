"""
基线模型（新增，不改动现有代码）：
- BiLSTMImputer   : 逐站双向 LSTM + 轻量站间聚合（与 sliding_window_impute 接口兼容）
- TransformerImputer : 逐站 Transformer Encoder + 轻量站间聚合
两者均接受 x [B,N,L], x_mask [B,N,L], irradiance [B,N,L]|None，返回 (x_hat [B,N,L], g)，
可直接被 sliding_window.py 的 sliding_window_impute 调用。
"""
from __future__ import annotations
import torch
import torch.nn as nn


class BiLSTMImputer(nn.Module):
    def __init__(self, n_pv: int, seq_len: int, hidden: int = 64, num_layers: int = 2):
        super().__init__()
        self.n_pv = n_pv
        self.seq_len = seq_len
        self.lstm = nn.LSTM(input_size=3, hidden_size=hidden, num_layers=num_layers,
                            bidirectional=True, batch_first=True)
        self.fuse = nn.Linear(2 * hidden, 2 * hidden)
        self.head = nn.Linear(4 * hidden, 1)

    def forward(self, x, x_mask, irradiance=None, hard_gate=False):
        # x [B,N,L], x_mask [B,N,L], irr [B,N,L]
        B, N, L = x.shape
        irr = irradiance if irradiance is not None else torch.zeros_like(x)
        feat = torch.stack([x, x_mask, irr], dim=-1)          # [B,N,L,3]
        h, _ = self.lstm(feat.reshape(B * N, L, 3))           # [B*N,L,2H]
        h = h.reshape(B, N, L, -1)
        h = torch.relu(self.fuse(h))                          # 逐 token 变换
        hg = h.mean(dim=1, keepdim=True)                      # 站均值 [B,1,L,2H]
        h = torch.cat([h, hg.expand(B, N, L, -1)], dim=-1)    # [B,N,L,4H]
        out = self.head(h).squeeze(-1)                        # [B,N,L]
        return torch.sigmoid(out), torch.ones(N, device=x.device)


class TransformerImputer(nn.Module):
    def __init__(self, n_pv: int, seq_len: int, d_model: int = 64, nhead: int = 4,
                 num_layers: int = 2):
        super().__init__()
        self.n_pv = n_pv
        self.seq_len = seq_len
        self.proj = nn.Linear(3, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=128, batch_first=True, dropout=0.1)
        self.enc = nn.TransformerEncoder(enc_layer, num_layers)
        self.fuse = nn.Linear(d_model, d_model)
        self.head = nn.Linear(2 * d_model, 1)

    def forward(self, x, x_mask, irradiance=None, hard_gate=False):
        B, N, L = x.shape
        irr = irradiance if irradiance is not None else torch.zeros_like(x)
        feat = torch.stack([x, x_mask, irr], dim=-1)          # [B,N,L,3]
        h = self.proj(feat)                                   # [B,N,L,d]
        h = h.reshape(B * N, L, -1)
        h = self.enc(h)                                       # [B*N,L,d]
        h = h.reshape(B, N, L, -1)
        h = torch.relu(self.fuse(h))
        hg = h.mean(dim=1, keepdim=True)
        h = torch.cat([h, hg.expand(B, N, L, -1)], dim=-1)
        out = self.head(h).squeeze(-1)
        return torch.sigmoid(out), torch.ones(N, device=x.device)
