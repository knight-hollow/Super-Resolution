import os
import re
import json
from glob import glob
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

from PIL import Image
import torchvision
import torchvision.transforms.functional as TF
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
import math

SCALE = 4

def set_seed(seed: int = 42):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def img_to_tensor_minus1_1(img: Image.Image) -> torch.Tensor:
    """PIL -> FloatTensor in [-1, 1], shape CHW"""
    x = TF.to_tensor(img)  # [0,1]
    x = x * 2.0 - 1.0
    return x


def tensor_minus1_1_to_0_1(x: torch.Tensor) -> torch.Tensor:
    return (x + 1.0) / 2.0

def save_checkpoint_pre(
    ckpt_dir: str,
    epoch: int,
    stage: str,
    G: nn.Module,
    D: Optional[nn.Module],
    opt_g: Optional[optim.Optimizer],
    opt_d: Optional[optim.Optimizer],
):
    ckpt_path = os.path.join(ckpt_dir, f"srgan_pre_epoch_{epoch:06d}.pth")
    meta_path = os.path.join(ckpt_dir, "latest.json")

    payload = {
        "epoch": epoch,
        "stage": stage,  # "init" or "gan"
        "G": G.state_dict(),
        "D": (D.state_dict() if D is not None else None),
        "opt_g": (opt_g.state_dict() if opt_g is not None else None),
        "opt_d": (opt_d.state_dict() if opt_d is not None else None),
    }
    torch.save(payload, ckpt_path)

    meta = {"epoch": epoch, "stage": stage, "ckpt_path": ckpt_path}
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[CKPT] Saved: {ckpt_path} (stage={stage})")

def save_checkpoint(
    ckpt_dir: str,
    epoch: int,
    stage: str,
    G: nn.Module,
    D: Optional[nn.Module],
    opt_g: Optional[optim.Optimizer],
    opt_d: Optional[optim.Optimizer],
):
    ckpt_path = os.path.join(ckpt_dir, f"srgan_gan_epoch_{epoch:06d}.pth")
    meta_path = os.path.join(ckpt_dir, "latest.json")

    payload = {
        "epoch": epoch,
        "stage": stage,  # "init" or "gan"
        "G": G.state_dict(),
        "D": (D.state_dict() if D is not None else None),
        "opt_g": (opt_g.state_dict() if opt_g is not None else None),
        "opt_d": (opt_d.state_dict() if opt_d is not None else None),
    }
    torch.save(payload, ckpt_path)

    meta = {"epoch": epoch, "stage": stage, "ckpt_path": ckpt_path}
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[CKPT] Saved: {ckpt_path} (stage={stage})")


def find_latest_checkpoint(ckpt_dir: str) -> Tuple[Optional[str], Optional[int], Optional[str]]:
    meta_path = os.path.join(ckpt_dir, "latest.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            ckpt_path = meta.get("ckpt_path")
            epoch = meta.get("epoch")
            stage = meta.get("stage")
            if ckpt_path and os.path.exists(ckpt_path):
                return ckpt_path, int(epoch), str(stage)
        except Exception:
            pass

    # fallback: scan files
    ckpts = sorted(glob(os.path.join(ckpt_dir, "srgan_epoch_*.pth")))
    if not ckpts:
        return None, None, None

    def _get_ep(p):
        m = re.search(r"srgan_epoch_(\d+)\.pth", os.path.basename(p))
        return int(m.group(1)) if m else -1

    ckpt_path = max(ckpts, key=_get_ep)
    return ckpt_path, _get_ep(ckpt_path), None


@torch.no_grad()
def save_grid(lr: torch.Tensor, sr: torch.Tensor, hr: torch.Tensor, out_path: str, nrow: int = 4):
    """
    lr/sr/hr: [-1,1], BCHW
    """
    lr01 = tensor_minus1_1_to_0_1(lr)
    sr01 = tensor_minus1_1_to_0_1(sr)
    hr01 = tensor_minus1_1_to_0_1(hr)

    # upscale LR for visualization
    lr_up = nn.functional.interpolate(lr01, scale_factor=SCALE, mode="bicubic", align_corners=False)

    # concat as [LR_up | SR | HR]
    vis = torch.cat([lr_up, sr01, hr01], dim=0)  # (3B, C, H, W)
    grid = torchvision.utils.make_grid(vis, nrow=nrow, padding=2)
    torchvision.utils.save_image(grid, out_path)
    print(f"[SAMPLE] Saved: {out_path}")

def unnormalize_minus1_1_to_01(x: torch.Tensor) -> torch.Tensor:
    # x in [-1,1] -> [0,1]
    return ((x + 1.0) * 0.5).clamp(0.0, 1.0)

def psnr_torch(sr_01: torch.Tensor, hr_01: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    # sr_01, hr_01 in [0,1], shape [N,C,H,W] or [N,1,H,W]
    mse = torch.mean((sr_01 - hr_01) ** 2, dim=(1,2,3))
    psnr = 10.0 * torch.log10(1.0 / (mse + eps))
    return psnr.mean()

def rgb_to_y(img_01: torch.Tensor) -> torch.Tensor:
    # img_01: [N,3,H,W] in [0,1]
    r, g, b = img_01[:, 0:1], img_01[:, 1:2], img_01[:, 2:3]
    return 0.299 * r + 0.587 * g + 0.114 * b

def validate_psnr_ssim(G, val_loader, device, use_y=True, max_batches=50):
    ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

    G.eval()
    psnr_sum, ssim_sum, n = 0.0, 0.0, 0

    for i, (lr_img, hr_img) in enumerate(val_loader):
        if max_batches is not None and i >= max_batches:
            break
        lr_img = lr_img.to(device, non_blocking=True)   # [-1,1]
        hr_img = hr_img.to(device, non_blocking=True)   # [-1,1]

        sr = G(lr_img)  # [-1,1] (通常 generator 输出同范围)

        sr_01 = unnormalize_minus1_1_to_01(sr)
        hr_01 = unnormalize_minus1_1_to_01(hr_img)

        if use_y and sr_01.shape[1] == 3:
            sr_m = rgb_to_y(sr_01)   # [N,1,H,W]
            hr_m = rgb_to_y(hr_01)
        else:
            sr_m, hr_m = sr_01, hr_01

        psnr_sum += float(psnr_torch(sr_m, hr_m))
        ssim_sum += float(ssim_fn(sr_m, hr_m))
        n += 1

    return psnr_sum / max(n, 1), ssim_sum / max(n, 1)

def _img_to_tensor_minus1_1_pil(img: Image.Image) -> torch.Tensor:
    """PIL RGB -> torch [1,3,H,W] in [-1,1]"""
    x = TF.to_tensor(img).unsqueeze(0)          # [0,1]
    x = x * 2.0 - 1.0                           # [-1,1]
    return x

def _tensor_minus1_1_to_pil(x: torch.Tensor) -> Image.Image:
    """torch [1,3,H,W] in [-1,1] -> PIL RGB"""
    x = (x + 1.0) * 0.5                         # [0,1]
    x = x.clamp(0.0, 1.0).squeeze(0)            # [3,H,W]
    return TF.to_pil_image(x)

# -----------------------------
# Metrics: PSNR / SSIM (torch)
# -----------------------------
def _to_01(x: torch.Tensor) -> torch.Tensor:
    """[-1,1] -> [0,1]"""
    return ((x + 1.0) * 0.5).clamp(0.0, 1.0)

def _rgb_to_y(x01: torch.Tensor) -> torch.Tensor:
    """
    x01: [1,3,H,W] in [0,1]
    return: [1,1,H,W] in [0,1]
    """
    r, g, b = x01[:, 0:1], x01[:, 1:2], x01[:, 2:3]
    # ITU-R BT.601 luma (commonly used in SR eval)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return y

def psnr_torch(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-12) -> float:
    """
    x,y: [1,C,H,W] in [0,1]
    """
    mse = torch.mean((x - y) ** 2).item()
    return 10.0 * math.log10(1.0 / max(mse, eps))

def _gaussian_window(window_size: int = 11, sigma: float = 1.5, device="cpu", dtype=torch.float32):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    g = g / g.sum()
    w = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)  # [1,1,ks,ks]
    return w

def ssim_torch(x: torch.Tensor, y: torch.Tensor, window_size: int = 11, sigma: float = 1.5,
               C1: float = 0.01**2, C2: float = 0.03**2) -> float:
    """
    x,y: [1,C,H,W] in [0,1]
    Returns mean SSIM over image (and channels).
    """
    device = x.device
    dtype = x.dtype
    C = x.shape[1]
    w = _gaussian_window(window_size, sigma, device=device, dtype=dtype)
    w = w.repeat(C, 1, 1, 1)  # [C,1,ks,ks]

    # conv needs groups=C to apply per-channel
    mu_x = torch.nn.functional.conv2d(x, w, padding=window_size // 2, groups=C)
    mu_y = torch.nn.functional.conv2d(y, w, padding=window_size // 2, groups=C)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = torch.nn.functional.conv2d(x * x, w, padding=window_size // 2, groups=C) - mu_x2
    sigma_y2 = torch.nn.functional.conv2d(y * y, w, padding=window_size // 2, groups=C) - mu_y2
    sigma_xy = torch.nn.functional.conv2d(x * y, w, padding=window_size // 2, groups=C) - mu_xy

    ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / ((mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2))
    return ssim_map.mean().item()

# -----------------------------
# Inference + optional metrics
# -----------------------------
def _img_to_tensor_minus1_1_pil(img: Image.Image) -> torch.Tensor:
    """PIL RGB -> torch [1,3,H,W] in [-1,1]"""
    x = TF.to_tensor(img).unsqueeze(0)          # [0,1]
    x = x * 2.0 - 1.0                           # [-1,1]
    return x

def _tensor_minus1_1_to_pil(x: torch.Tensor) -> Image.Image:
    """torch [1,3,H,W] in [-1,1] -> PIL RGB"""
    x = (x + 1.0) * 0.5                         # [0,1]
    x = x.clamp(0.0, 1.0).squeeze(0)            # [3,H,W]
    return TF.to_pil_image(x)
