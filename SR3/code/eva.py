import numpy as np
from PIL import Image

import torch
import torchvision.transforms as T
import lpips

from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def rgb2y(img):
    """
    img: numpy array, range [0,1], shape (H,W,3)
    return: Y channel, range [0,1]
    """
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return y


def load_image_np(path):
    img = Image.open(path).convert("RGB")
    img = np.array(img).astype(np.float32) / 255.0
    return img


def load_image_tensor(path, device):
    """
    For LPIPS: return tensor in range [-1, 1], shape [1,3,H,W]
    """
    img = Image.open(path).convert("RGB")
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    return transform(img).unsqueeze(0).to(device)


def compute_psnr_ssim_lpips(sr_path, hr_path, crop_border=4):
    # =====================
    # PSNR / SSIM (Y channel)
    # =====================
    sr = load_image_np(sr_path)
    hr = load_image_np(hr_path)

    assert sr.shape == hr.shape, "SR and HR must have the same size!"

    if crop_border > 0:
        sr_eval = sr[crop_border:-crop_border, crop_border:-crop_border, :]
        hr_eval = hr[crop_border:-crop_border, crop_border:-crop_border, :]
    else:
        sr_eval = sr
        hr_eval = hr

    sr_y = rgb2y(sr_eval)
    hr_y = rgb2y(hr_eval)

    psnr = peak_signal_noise_ratio(hr_y, sr_y, data_range=1.0)
    ssim = structural_similarity(hr_y, sr_y, data_range=1.0)

    # =====================
    # LPIPS (RGB, perceptual)
    # =====================
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sr_t = load_image_tensor(sr_path, device)
    hr_t = load_image_tensor(hr_path, device)

    loss_fn = lpips.LPIPS(net='alex').to(device)

    with torch.no_grad():
        lpips_val = loss_fn(sr_t, hr_t).item()

    return psnr, ssim, lpips_val


if __name__ == "__main__":
    sr_img = "sr_out_test_diff_slide.png"
    hr_img = "dataset/DIV2K/DIV2K_valid_HR/0801.png"

    psnr, ssim, lpips_val = compute_psnr_ssim_lpips(
        sr_img,
        hr_img,
        crop_border=4
    )

    print(f"PSNR (Y):  {psnr:.2f} dB")
    print(f"SSIM (Y):  {ssim:.4f}")
    print(f"LPIPS ↓ :  {lpips_val:.4f}")
