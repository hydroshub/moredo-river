import os
import sys
import importlib
import torch
import random
import warnings
import numpy as np


def load_config(config_path):
    config_path = os.path.abspath(config_path)
    sys.path.insert(0, os.path.dirname(config_path))  # allow configs to inherit each other
    sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs"))  # shared configs
    spec = importlib.util.spec_from_file_location("config", config_path)
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)
    sys.modules["config"] = config
    return config


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def masked_nse_metric(pred, target, eps=1e-6):
    """NSE as a metric (higher = better). Accepts pre-concatenated tensors."""
    valid = torch.isfinite(target)
    pred   = pred[valid]
    target = target[valid]

    if target.numel() == 0:
        return float("nan")

    ss_res = ((pred - target) ** 2).sum()
    ss_tot = ((target - target.mean()) ** 2).sum()
    return (1.0 - ss_res / (ss_tot + eps)).item()


def masked_nse_loss(pred, target, eps=1e-6):
    valid = torch.isfinite(target)
    pred = pred[valid]
    target = target[valid]

    if pred.numel() == 0:
        warnings.warn("masked_nse_loss: No valid elements! Returning 0.0")
        return torch.tensor(0.0, device=target.device)

    # If target is constant, R2 is defined as 0.0
    if torch.allclose(target, target.mean()):
        warnings.warn("masked_nse_loss: Target is constant! Returning 0.0")
        return torch.tensor(0.0, device=target.device)

    ss_res = torch.sum((pred - target) ** 2)
    ss_tot = torch.sum((target - target.mean()) ** 2)

    return ss_res / (ss_tot + eps)

def basin_target_stats(target):
    """Per-basin std and valid count, NaN-aware. target [B, T] → (s_b [B, 1], n_b [B, 1])."""
    valid = torch.isfinite(target)
    n_b = valid.sum(dim=1, keepdim=True)                                   # [B, 1]
    t0 = torch.where(valid, target, torch.zeros_like(target))
    mean_b = t0.sum(dim=1, keepdim=True) / n_b.clamp(min=1)
    var_b = (torch.where(valid, target - mean_b, torch.zeros_like(target)) ** 2).sum(dim=1, keepdim=True) / n_b.clamp(min=1)
    return var_b.sqrt().detach(), n_b


def masked_nse_star_loss(pred, target, eps=0.1, min_obs=10, basin_stats=None):
    """NSE* loss: squared errors weighted by 1 / (s_b + eps)², mean over valid elements. pred, target: [B, T].
    basin_stats: optional (s_b, n_b) of the full split, for TBPTT segments."""
    valid = torch.isfinite(target)
    s_b, n_b = basin_stats if basin_stats is not None else basin_target_stats(target)

    # Exclude basins with too few observations
    valid = valid & (n_b >= min_obs)
    if not valid.any():
        warnings.warn("masked_nse_star_loss: No valid elements! Returning 0.0")
        return torch.tensor(0.0, device=target.device)

    weights = 1.0 / (s_b + eps) ** 2                                       # [B, 1]
    sq_err = (pred - torch.where(valid, target, pred)) ** 2                # 0 where invalid
    return (weights * sq_err)[valid].mean()


def target_loss(k, p, t, basin_stats=None):
    """Loss for target k by config.LOSS_TYPE (str or dict per target)."""
    import config
    loss_type = config.LOSS_TYPE if isinstance(config.LOSS_TYPE, str) else config.LOSS_TYPE[k]
    if loss_type == "nse_star":
        return masked_nse_star_loss(p, t, eps=config.NSE_STAR_EPS[k], basin_stats=basin_stats)
    elif loss_type == "nse_pooled":
        return masked_nse_loss(p, t)
    raise ValueError(f"Unknown LOSS_TYPE for '{k}': {loss_type}")


