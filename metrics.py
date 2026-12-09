import numpy as np


def mae(p, t, m=None):
    if m is not None: p, t = p[m], t[m]
    return float(np.mean(np.abs(p - t)))


def rmse(p, t, m=None):
    if m is not None: p, t = p[m], t[m]
    return float(np.sqrt(np.mean((p - t) ** 2)))


def r2(p, t, m=None):
    if m is not None: p, t = p[m], t[m]
    return float(1 - np.sum((t - p) ** 2) / (np.sum((t - np.mean(t)) ** 2) + 1e-12))


def physical_violation_rate(pred, true, night_mask, pmax, rate_max):
    pred = np.asarray(pred); night_mask = np.asarray(night_mask); pmax = np.asarray(pmax)
    night_viol = float(np.mean(np.abs(pred[night_mask]) > 0.02))
    over_cap = float(np.mean(pred > pmax[None, :] * 1.05)) if pred.ndim == 2 else 0.0
    rate_viol = float(np.mean(np.abs(pred[1:] - pred[:-1]) > rate_max)) if pred.ndim == 2 else 0.0
    return {"night_violation": night_viol, "over_capacity": over_cap, "rate_violation": rate_viol}
