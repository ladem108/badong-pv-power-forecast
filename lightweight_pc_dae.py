"""
改进版 v4（加辐照输入）：显式 mask 通道 + 辐照通道 + 仅缺失点计算 loss。
- 输入 [B, 3N, L]：前 N 通道是功率（缺失处填 0），中间 N 通道是 mask（1=已知, 0=缺失），
  后 N 通道是归一化辐照（每站一个，0~1）
- Encoder 用深度可分离 1D 卷积，N 个 PV 作为空间通道
- RPVGate 保留但默认旁路（g=1），先把补全任务学好再启用 RPV 选择
"""
from __future__ import annotations
import torch
import torch.nn as nn
from .layers import DepthwiseSeparableConv1d, RPVGate


class LightweightPhysicDAE(nn.Module):
    def __init__(self, n_pv: int, seq_len: int, hidden_dim: int = 64, latent_dim: int = 128,
                 per_station_eff: bool = False):
        super().__init__()
        self.n_pv = n_pv
        self.seq_len = seq_len

        # 输入通道 = 3 * n_pv（功率 + mask + 辐照）
        in_ch = 3 * n_pv

        self.enc_ds1 = DepthwiseSeparableConv1d(in_ch, hidden_dim, kernel_size=7, padding=3)
        self.pool1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=4, stride=2, padding=1)
        self.enc_ds2 = DepthwiseSeparableConv1d(hidden_dim, hidden_dim * 2, kernel_size=5, padding=2)
        self.pool2 = nn.Conv1d(hidden_dim * 2, hidden_dim * 2, kernel_size=4, stride=2, padding=1)

        self._enc_l = seq_len // 4
        self.enc_fc = nn.Linear(hidden_dim * 2 * self._enc_l, latent_dim)

        self.dec_fc = nn.Linear(latent_dim, hidden_dim * 2 * self._enc_l)
        self.up1 = nn.ConvTranspose1d(hidden_dim * 2, hidden_dim, kernel_size=4, stride=2, padding=1)
        self.dec_ds1 = DepthwiseSeparableConv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2)
        self.up2 = nn.ConvTranspose1d(hidden_dim, hidden_dim, kernel_size=4, stride=2, padding=1)
        # 输出层：标准（网络残差）
        self.dec_ds2 = DepthwiseSeparableConv1d(hidden_dim, n_pv, kernel_size=7, padding=3)

        self.gate = RPVGate(n_pv)
        self.use_gate = False   # v3 先旁路 gate

        # 物理 bias 参数：归一化效率（p_norm ≈ eff_norm × irr_norm），初始 0.25（巴东实测 ~0.16-0.25）
        self.per_station_eff = bool(per_station_eff)
        if self.per_station_eff:
            self.eff_norm = nn.Parameter(torch.full((n_pv,), 0.25, dtype=torch.float32))
        else:
            self.eff_norm = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        # 输出端物理先验偏置开关：True=注入（PC-DAE 本文），False=仅去输出端先验项（无约束 DAE 消融）
        self.use_phys_bias = True

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor,
                irradiance: torch.Tensor = None, hard_gate: bool = False):
        """
        x:          [B, N, L] 归一化功率（缺失处填 0）
        x_mask:     [B, N, L] 1=已知观测, 0=缺失
        irradiance: [B, N, L] 归一化辐照（0~1），None 时自动填 0 通道
        返回: x_hat [B, N, L], g [N]
        """
        B, N, L = x.shape
        if self.use_gate:
            g = self.gate(hard=hard_gate)
            x = x * g.view(1, N, 1)
        else:
            g = torch.ones(N, device=x.device)

        if irradiance is None:
            irr = torch.zeros_like(x)
        else:
            irr = irradiance
        # 拼接成 [B, 3N, L]：功率 + mask + 辐照
        h = torch.cat([x, x_mask, irr], dim=1)

        # ---- Encoder ----
        h = self.enc_ds1(h)
        h = torch.relu(self.pool1(h))
        h = self.enc_ds2(h)
        h = torch.relu(self.pool2(h))

        z = self.enc_fc(h.flatten(1))

        # ---- Decoder ----
        d = self.dec_fc(z).view(B, -1, self._enc_l)
        d = torch.relu(self.up1(d))
        d = self.dec_ds1(d)
        d = torch.relu(self.up2(d))
        d = self.dec_ds2(d)
        if d.shape[-1] != L:
            d = d[..., :L]
        # 物理 bias（初始化即物理：输出≈eff×irr，网络只学残差修正）
        if irradiance is not None and self.use_phys_bias:
            eff = self.eff_norm.view(1, -1, 1) if self.per_station_eff else self.eff_norm
            base = eff * torch.clamp(irradiance, 0, 1)
            base = torch.clamp(base, 1e-6, 1 - 1e-6)
            d = d + torch.logit(base)
        x_hat = torch.sigmoid(d)
        return x_hat, g

    @staticmethod
    def hard_postprocess(x_hat_norm, capacity, night_mask, night_tol=0.02):
        x_hat = x_hat_norm * capacity.view(1, -1, 1)
        x_hat = torch.clamp(x_hat, min=0.0)
        x_hat = torch.clamp(x_hat, max=capacity.view(1, -1, 1) * 1.05)
        x_hat = x_hat.masked_fill(night_mask, 0.0)
        return x_hat
