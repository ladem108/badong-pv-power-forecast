"""物理约束损失。"""
from __future__ import annotations
import torch


def hard_penalty(x_hat_norm):
    over = torch.relu(x_hat_norm - 1.0)
    under = torch.relu(-x_hat_norm)
    return over.pow(2).mean() + under.pow(2).mean()


def night_penalty(x_hat_norm, night_mask):
    if night_mask.dtype != torch.bool:
        night_mask = night_mask.bool()
    return x_hat_norm[night_mask].pow(2).mean() if night_mask.any() else torch.tensor(0.0, device=x_hat_norm.device)


def rate_penalty(x_hat_kw, rate_max):
    d = x_hat_kw[:, :, 1:] - x_hat_kw[:, :, :-1]
    return torch.relu(torch.abs(d) - rate_max).pow(2).mean()


def monotonic_penalty(x_hat_norm, irradiance_norm, night_mask):
    dp = x_hat_norm[:, :, 1:] - x_hat_norm[:, :, :-1]
    di = irradiance_norm[:, :, 1:] - irradiance_norm[:, :, :-1]
    nm = ~night_mask[:, :, 1:]
    return torch.relu(-dp * di) * nm


def physics_loss(x_hat_norm, capacity, night_mask, irradiance_norm, rate_max_kw_per_step,
                 lambda_hard=10.0, lambda_night=5.0, lambda_rate=1.0, lambda_mono=0.5):
    x_hat_kw = x_hat_norm * capacity.view(1, -1, 1)
    lh = hard_penalty(x_hat_norm)
    ln = night_penalty(x_hat_norm, night_mask)
    lr = rate_penalty(x_hat_kw, rate_max_kw_per_step)
    lm = monotonic_penalty(x_hat_norm, irradiance_norm, night_mask).mean()
    total = lambda_hard * lh + lambda_night * ln + lambda_rate * lr + lambda_mono * lm
    return {"physics_total": total, "hard": lh.detach(), "night": ln.detach(),
            "rate": lr.detach(), "mono": lm.detach()}
