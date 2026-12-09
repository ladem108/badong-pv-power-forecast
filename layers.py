"""
通用层：深度可分离 1D 卷积、RPV 二值选择门。
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv1d(nn.Module):
    """
    深度可分离 1D 卷积：
      depthwise  : 每个输入通道独立卷积（在时间维上提特征）
      pointwise  : 1x1 卷积融合通道（跨 PV / 跨特征融合）
    相比标准 Conv1d，参数量近似减少为 1/kc + 1/(C_out)，显著轻量化。
    """
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1):
        super().__init__()
        self.depthwise = nn.Conv1d(
            in_ch, in_ch, kernel_size=kernel_size, padding=padding, groups=in_ch, bias=False
        )
        self.pointwise = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=True)
        self.bn = nn.BatchNorm1d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        return F.relu(self.bn(x))


class RPVGate(nn.Module):
    """
    RPV 选择门：为每个 PV 学一个 [0,1] 的软门 g_i。
    训练时用 sigmoid 松弛；推理时阈值化得到二值选择。
    L1 正则让多数 g_i 趋近 0，从而选出少量 RPV。
    """
    def __init__(self, n_pv: int):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(n_pv))

    def forward(self, hard: bool = False, threshold: float = 0.5) -> torch.Tensor:
        if hard:
            return (torch.sigmoid(self.logits) > threshold).float()
        return torch.sigmoid(self.logits)

    def sparsity_loss(self) -> torch.Tensor:
        return torch.mean(torch.sigmoid(self.logits))
