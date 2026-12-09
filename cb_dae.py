"""CB-DAE baseline v3：同样用 mask 通道，输入 [B, 2N, L]。"""
from __future__ import annotations
import torch
import torch.nn as nn
from .layers import RPVGate


class CBDenoisingAE(nn.Module):
    def __init__(self, n_pv, seq_len, hidden_dim=64, latent_dim=128):
        super().__init__()
        self.n_pv = n_pv
        self.seq_len = seq_len
        in_ch = 2 * n_pv

        self.enc = nn.Sequential(
            nn.Conv1d(in_ch, hidden_dim, kernel_size=7, padding=3, stride=2),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim * 2, kernel_size=5, padding=2, stride=2),
            nn.ReLU(),
        )
        self._enc_l = seq_len // 4
        self.enc_fc = nn.Linear(hidden_dim * 2 * self._enc_l, latent_dim)
        self.dec_fc = nn.Linear(latent_dim, hidden_dim * 2 * self._enc_l)
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(hidden_dim * 2, hidden_dim, kernel_size=5, padding=2,
                              stride=2, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(hidden_dim, n_pv, kernel_size=7, padding=3,
                               stride=2, output_padding=1),
        )
        self.gate = RPVGate(n_pv)

    def forward(self, x, x_mask, hard_gate=False):
        B, N, L = x.shape
        g = torch.ones(N, device=x.device)
        h = torch.cat([x, x_mask], dim=1)
        h = self.enc(h)
        z = self.enc_fc(h.flatten(1))
        d = self.dec_fc(z).view(B, -1, self._enc_l)
        d = self.dec(d)
        if d.shape[-1] != L:
            d = d[..., :L]
        return torch.sigmoid(d), g
