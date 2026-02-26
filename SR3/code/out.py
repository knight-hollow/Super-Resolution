import os
import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.utils import save_image

from train import DiffTrainer
from model import UNet


def _pad_to_multiple(x: torch.Tensor, multiple: int, mode: str = "reflect"):
    _, _, h, w = x.shape
    pad_h = (multiple - (h % multiple)) % multiple
    pad_w = (multiple - (w % multiple)) % multiple
    if pad_h == 0 and pad_w == 0:
        return x, (0, 0)
    import torch.nn.functional as F
    x = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
    return x, (pad_h, pad_w)


def _unpad(x: torch.Tensor, pad_h: int, pad_w: int):
    if pad_h == 0 and pad_w == 0:
        return x
    return x[..., : x.shape[-2] - pad_h, : x.shape[-1] - pad_w]


def _hann2d(h: int, w: int, device: str):
    wy = torch.hann_window(h, periodic=False, device=device)
    wx = torch.hann_window(w, periodic=False, device=device)
    win = (wy[:, None] * wx[None, :]).clamp_min(1e-6)
    return win


@torch.no_grad()
def sr_from_lr(
    lr_path: str,
    out_path: str = "sr_out.png",
    ckpt_path: str = "./checkpoints/last.pt",
    sample_steps: int = 100,     # MPS上建议 50~100
    beta_end: float = 0.02,
    patch_hr: int = 256,         # 256不行就 192/128
    overlap: int = 64,
    pad_multiple: int = 16,
):
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    # 1) init trainer
    trainer = DiffTrainer()
    settings = {
        "steps": 2000,
        "sample_steps": 100,
        "crop_size": 64,     # training patch size，仅用于兼容trainer初始化
        "model": UNet,
        "args": (64,),
        "mgpu": False,
        "master": True,
        "device": device,
        "virtual_device": device,
        "addr": "127.0.0.1",
        "port": "12345",
    }
    for k, v in settings.items():
        setattr(trainer, k, v)
    trainer._setup_exec_env(device, 1, settings)

    # 2) load checkpoint
    states = torch.load(ckpt_path, map_location="cpu")
    trainer.ema_net.load_state_dict(states["ema_net"])
    trainer.ema_net.eval()

    # 3) update sampling schedule
    trainer.ema_net.sample_steps = sample_steps
    betas = torch.linspace(1e-4, beta_end, steps=sample_steps).to(device)
    alphas = 1.0 - betas
    alphas_bar = torch.cumprod(alphas, dim=0)

    trainer.ema_net.sample_alphas_bar = alphas_bar
    trainer.ema_net.sample_one_over_sqrt_alphas = torch.sqrt(1.0 / alphas)
    trainer.ema_net.sample_betas_over_sqrt_one_minus_alphas_bar = betas / torch.sqrt(1.0 - alphas_bar)
    trainer.ema_net.sample_sigmas = torch.sqrt(betas)

    # 4) load LR (no resize)
    lr_img = Image.open(lr_path).convert("RGB")
    lr_tensor = T.ToTensor()(lr_img).unsqueeze(0).to(device)  # [1,3,h,w]

    # 5) build condition (LR bicubic upsample to HR)
    img_cond = torch.clip(trainer.upsample(lr_tensor), 0.0, 1.0)  # [1,3,H,W]

    # 6) pad whole image for tiling convenience
    img_cond, (pad_h, pad_w) = _pad_to_multiple(img_cond, pad_multiple, mode="reflect")
    _, _, H, W = img_cond.shape

    # 7) sliding window inference on HR-space
    stride = patch_hr - overlap
    if stride <= 0:
        raise ValueError("overlap must be smaller than patch_hr")

    out = torch.zeros((1, 3, H, W), device=device)
    wsum = torch.zeros((1, 1, H, W), device=device)
    win = _hann2d(patch_hr, patch_hr, device=device)[None, None, :, :]  # [1,1,ph,pw]

    ys = list(range(0, max(H - patch_hr, 0) + 1, stride))
    xs = list(range(0, max(W - patch_hr, 0) + 1, stride))
    if ys[-1] != H - patch_hr:
        ys.append(H - patch_hr)
    if xs[-1] != W - patch_hr:
        xs.append(W - patch_hr)

    total = len(ys) * len(xs)
    idx = 0
    print(f"SR tiles: {total}, HR size: {H}x{W}, steps={sample_steps}")

    for y in ys:
        for x in xs:
            idx += 1
            print(f"  tile {idx}/{total} @ (y={y}, x={x})")

            cond_patch = img_cond[:, :, y:y + patch_hr, x:x + patch_hr]
            cond_patch, (ph_pad, pw_pad) = _pad_to_multiple(cond_patch, pad_multiple, mode="reflect")

            x_T = torch.randn_like(cond_patch)
            sr_patch = trainer.ema_net.sample(x_T, cond_patch)
            sr_patch = _unpad(sr_patch, ph_pad, pw_pad)

            out[:, :, y:y + patch_hr, x:x + patch_hr] += sr_patch * win
            wsum[:, :, y:y + patch_hr, x:x + patch_hr] += win

            if device == "mps":
                torch.mps.empty_cache()

    sr_full = out / wsum.clamp_min(1e-6)

    # 8) unpad to original HR size
    sr_full = _unpad(sr_full, pad_h, pad_w)

    # 9) save
    save_image(sr_full, out_path, normalize=False)
    print(f"Saved SR to: {out_path}")


if __name__ == "__main__":
    lr_img_path = "./datasets/test2.jpg"
    out_img_path = "sr_out_from_lr.png"

    if not os.path.exists(lr_img_path):
        raise FileNotFoundError(f"LR image not found: {lr_img_path}")

    sr_from_lr(
        lr_path=lr_img_path,
        out_path=out_img_path,
        ckpt_path="./checkpoints/last.pt",
        sample_steps=100,   # 先跑通；想更好再改成150/250
        beta_end=0.02,
        patch_hr=256,       # OOM就降到192/128
        overlap=64,
        pad_multiple=16,
    )