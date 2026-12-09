"""滑动窗口补全 v3：传 mask 通道。"""
from __future__ import annotations
import torch


@torch.no_grad()
def sliding_window_impute(model, power_full, missing_mask, capacity, night_mask,
                          irradiance=None, window_len=96, stride=24, device="cpu"):
    model.eval()
    T, N = power_full.shape
    capacity = capacity.to(device)
    out = power_full.clone().to(device)
    night_dev = night_mask.to(device)
    irr_dev = irradiance.to(device) if irradiance is not None else None

    for start in range(0, T - window_len + 1, stride):
        end = start + window_len
        win_pow = out[start:end, :]
        win_miss = missing_mask[start:end, :].to(device)
        win_night = night_dev[start:end, :]
        win_irr = irr_dev[start:end, :] if irr_dev is not None else None

        # 归一化 + 缺失处填 0
        x_norm = torch.clamp(win_pow / capacity.view(1, -1), 0, 1).T.unsqueeze(0)
        x_norm = x_norm.masked_fill(win_miss.T.unsqueeze(0), 0.0)
        m_in = (~win_miss).T.unsqueeze(0).float()   # [1, N, L]

        if win_irr is not None:
            irr_norm = torch.clamp(win_irr / 1000.0, 0, 1).T.unsqueeze(0)
        else:
            irr_norm = None

        x_hat_norm, _ = model(x_norm.to(device), m_in.to(device),
                              irr_norm.to(device) if irr_norm is not None else None,
                              hard_gate=False)
        x_hat_kw = x_hat_norm * capacity.view(1, -1, 1)
        x_hat_kw = torch.clamp(x_hat_kw, torch.zeros_like(x_hat_kw),
                               capacity.view(1, -1, 1) * 1.05)
        x_hat_kw = x_hat_kw.masked_fill(win_night.T.unsqueeze(0), 0.0)
        x_hat_kw = x_hat_kw.squeeze(0).permute(1, 0)

        out[start:end, :] = torch.where(win_miss, x_hat_kw, win_pow)

    return out.cpu()
