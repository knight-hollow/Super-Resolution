import os
import math
import torch
import torchvision.transforms as T
from PIL import Image

from train import DiffTrainer
from model import UNet
from metrics import Metrics
from torchvision.utils import save_image


def _pad_to_multiple(x: torch.Tensor, multiple: int, mode: str = "reflect"):
    """
    Pad BCHW tensor on H/W so that H and W are multiples of `multiple`.
    Returns: padded_tensor, (pad_h, pad_w)
    """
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
    """
    Smooth blending window to reduce seams: 2D Hann window in [0,1].
    """
    wy = torch.hann_window(h, periodic=False, device=device)
    wx = torch.hann_window(w, periodic=False, device=device)
    win = wy[:, None] * wx[None, :]
    win = win.clamp_min(1e-6)  # avoid zeros
    return win


@torch.no_grad()
def diffusion_sr_patch(trainer: DiffTrainer, img_cond_patch: torch.Tensor, sample_steps: int):
    """
    Run diffusion sampling for a single HR-size condition patch.
    img_cond_patch: [1,3,Hp,Wp]
    returns sr_patch: [1,3,Hp,Wp]
    """
    x_T = torch.randn_like(img_cond_patch)
    sr_patch = trainer.ema_net.sample(x_T, img_cond_patch)
    return sr_patch


def sliding_window_diffusion_sr(
    lr_path: str,
    hr_path: str = None,
    out_sr: str = "sr_out_0801_diff_slide.png",
    out_compare: str = "compare_0801_diff_slide.png",
    sample_steps: int = 100,   # ⭐整图建议先 50~100，250 会非常慢
    beta_end: float = 0.02,
    patch_hr: int = 256,       # HR patch size (must fit your VRAM/MPS)
    overlap: int = 64,         # overlap in HR pixels (reduce seams)
    pad_multiple: int = 16,    # make patch divisible by UNet downsampling factor
):
    """
    Full-image SR via sliding window (memory-safe for MPS).
    - No content cropping: output is full resolution.
    - Uses overlap + Hann blending to reduce seams.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = "./checkpoints/last.pt"

    # 1) init trainer
    trainer = DiffTrainer()
    settings = {
        "steps": 2000,
        "sample_steps": 100,
        "crop_size": 64,      # training patch size, keep for compatibility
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

    # 2) load weights
    print(f"Loading model checkpoint from {ckpt_path}...")
    states = torch.load(ckpt_path, map_location="cpu")
    trainer.ema_net.load_state_dict(states["ema_net"])
    trainer.ema_net.eval()

    # 3) update sampling schedule (no retraining)
    trainer.ema_net.sample_steps = sample_steps
    betas = torch.linspace(start=1e-4, end=beta_end, steps=sample_steps).to(device)
    alphas = 1.0 - betas
    alphas_bar = torch.cumprod(alphas, dim=0)

    trainer.ema_net.sample_alphas_bar = alphas_bar
    trainer.ema_net.sample_one_over_sqrt_alphas = torch.sqrt(1.0 / alphas)
    trainer.ema_net.sample_betas_over_sqrt_one_minus_alphas_bar = betas / torch.sqrt(1.0 - alphas_bar)
    trainer.ema_net.sample_sigmas = torch.sqrt(betas)

    # 4) load LR, build condition (HR size)
    lr_img = Image.open(lr_path).convert("RGB")
    transform = T.ToTensor()
    lr_tensor = transform(lr_img).unsqueeze(0).to(device)  # [1,3,h,w]

    with torch.no_grad():
        img_cond = torch.clip(trainer.upsample(lr_tensor), 0.0, 1.0)  # [1,3,H,W] (HR size)

    # optional HR GT for metrics
    hr_tensor = None
    if hr_path is not None and os.path.exists(hr_path):
        hr_img = Image.open(hr_path).convert("RGB")
        hr_tensor = transform(hr_img).unsqueeze(0).to(device)
        if hr_tensor.shape[-2:] != img_cond.shape[-2:]:
            print(
                f"[Warn] HR size {tuple(hr_tensor.shape[-2:])} != cond size {tuple(img_cond.shape[-2:])}. "
                "Resizing HR to match cond size for metrics."
            )
            hr_img = hr_img.resize((img_cond.shape[-1], img_cond.shape[-2]), Image.BICUBIC)
            hr_tensor = transform(hr_img).unsqueeze(0).to(device)

    # 5) pad whole condition to simplify tiling
    img_cond, (pad_h, pad_w) = _pad_to_multiple(img_cond, multiple=pad_multiple, mode="reflect")
    if hr_tensor is not None:
        hr_tensor, _ = _pad_to_multiple(hr_tensor, multiple=pad_multiple, mode="reflect")

    _, _, H, W = img_cond.shape
    stride = patch_hr - overlap
    assert stride > 0, "overlap must be smaller than patch_hr"

    # 6) output buffers
    out = torch.zeros((1, 3, H, W), device=device)
    wsum = torch.zeros((1, 1, H, W), device=device)

    # blending window
    win = _hann2d(patch_hr, patch_hr, device=device)[None, None, :, :]  # [1,1,ph,pw]

    # 7) sliding window
    ys = list(range(0, max(H - patch_hr, 0) + 1, stride))
    xs = list(range(0, max(W - patch_hr, 0) + 1, stride))
    if ys[-1] != H - patch_hr:
        ys.append(H - patch_hr)
    if xs[-1] != W - patch_hr:
        xs.append(W - patch_hr)

    total_tiles = len(ys) * len(xs)
    tile_id = 0

    print(f"Sliding-window SR: H={H}, W={W}, patch_hr={patch_hr}, overlap={overlap}, tiles={total_tiles}")

    for y in ys:
        for x in xs:
            tile_id += 1
            print(f"  Tile {tile_id}/{total_tiles} at (y={y}, x={x})")

            cond_patch = img_cond[:, :, y:y + patch_hr, x:x + patch_hr]  # [1,3,ph,pw]

            # Safety: ensure patch divisible by pad_multiple
            cond_patch, (ph_pad, pw_pad) = _pad_to_multiple(cond_patch, multiple=pad_multiple, mode="reflect")

            sr_patch = diffusion_sr_patch(trainer, cond_patch, sample_steps=sample_steps)
            sr_patch = _unpad(sr_patch, ph_pad, pw_pad)  # back to [1,3,ph,pw]

            # blend
            out[:, :, y:y + patch_hr, x:x + patch_hr] += sr_patch * win
            wsum[:, :, y:y + patch_hr, x:x + patch_hr] += win

            # free MPS cache
            if device == "mps":
                torch.mps.empty_cache()

    sr_full = out / wsum.clamp_min(1e-6)

    # 8) unpad to original HR size
    sr_full = _unpad(sr_full, pad_h, pad_w)
    img_cond_out = _unpad(img_cond, pad_h, pad_w)
    hr_out = _unpad(hr_tensor, pad_h, pad_w) if hr_tensor is not None else None

    # 9) metrics
    if hr_out is not None:
        metrics_calc = Metrics().to(device)
        metrics_calc.update(sr_full, hr_out)

        total_samples = metrics_calc.get_stored_samples_num()
        psnr = metrics_calc.psnr_sum / total_samples
        ssim_val = metrics_calc.ssim_sum / total_samples

        print("\n" + "=" * 36)
        print(f"Full-image evaluation (steps: {sample_steps})")
        print(f"PSNR: {psnr:.2f} dB")
        print(f"SSIM: {ssim_val:.4f}")
        print("=" * 36)

    # 10) save
    save_image(sr_full, out_sr, normalize=False)
    print(f"SR saved to: {out_sr}")

    if hr_out is not None:
        comparison = torch.cat([img_cond_out, sr_full, hr_out], dim=3)
        save_image(comparison, out_compare, normalize=False)
        print(f"Comparison saved to: {out_compare}")
    else:
        comparison = torch.cat([img_cond_out, sr_full], dim=3)
        save_image(comparison, out_compare, normalize=False)
        print(f"Comparison (cond|sr) saved to: {out_compare}")


if __name__ == "__main__":
    my_lr = "dataset/DIV2K/DIV2K_valid_LR_bicubic/X4/0801x4.png"
    my_hr = "dataset/DIV2K/DIV2K_valid_HR/0801.jpg"

    if os.path.exists(my_lr):
        sliding_window_diffusion_sr(
            lr_path=my_lr,
            hr_path=my_hr if os.path.exists(my_hr) else None,
            out_sr="sr_out_test_diff_slide.png",
            out_compare="compare_test_diff_slide.png",
            sample_steps=250,
            beta_end=0.02,
            patch_hr=256,         
            overlap=64,
            pad_multiple=16,
        )
    else:
        print(f"Please check if the LR path exists: {my_lr}")