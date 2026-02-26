import os
import re
import json
import time
from glob import glob
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from PIL import Image
from tqdm import tqdm
import torchvision
import torchvision.transforms.functional as TF

from model import SRGAN_G, SRGAN_D
from vgg import VGG19_Pool4
from datasets import DIV2KPairedDataset
from util import *


 
SCALE = 4
NUM_WORKERS = 4
PIN_MEMORY = True

CHECKPOINT_DIR = "./checkpoints-srgan"
SAMPLE_DIR = "./samples-srgan"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(SAMPLE_DIR, exist_ok=True)

def train_srgan(
    train_hr_dir: str,
    train_lr_x4_dir: str,
    val_hr_dir: str,
    val_lr_x4_dir: str,
    batch_size: int = 8,
    n_epoch_init: int = 100,
    n_epoch_gan: int = 2000,
    lr_g: float = 1e-4,
    lr_d: float = 5e-5,
    save_every: int = 10,
    device: str = "cuda",
):
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device}")

    # data
    train_set = DIV2KPairedDataset(train_hr_dir, train_lr_x4_dir, train=True)
    val_set = DIV2KPairedDataset(val_hr_dir, val_lr_x4_dir, train=False)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY, drop_last=True
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY, drop_last=True
    )

    # models
    G = SRGAN_G(scale=SCALE).to(device)
    D = SRGAN_D().to(device)
    VGG = VGG19_Pool4().to(device)

    # losses
    mse = nn.MSELoss()
    bce = nn.BCEWithLogitsLoss()

    # optimizers
    opt_g = optim.Adam(G.parameters(), lr=lr_g, betas=(0.9, 0.999))
    opt_d = optim.Adam(D.parameters(), lr=lr_d, betas=(0.9, 0.999))

    # resume
    ckpt_path, last_epoch, last_stage = find_latest_checkpoint(CHECKPOINT_DIR)
    start_init = 0
    start_gan = 0

    if ckpt_path is not None:
        print(f"[CKPT] Loading: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device)
        G.load_state_dict(ckpt["G"])
        if ckpt.get("D") is not None:
            D.load_state_dict(ckpt["D"])
        if ckpt.get("opt_g") is not None:
            opt_g.load_state_dict(ckpt["opt_g"])
        if ckpt.get("opt_d") is not None:
            opt_d.load_state_dict(ckpt["opt_d"])

        stage = ckpt.get("stage", last_stage or "gan")
        ep = int(ckpt.get("epoch", last_epoch if last_epoch is not None else 0))
        print(f"[CKPT] Resumed at epoch={ep}, stage={stage}")

        if stage == "init":
            start_init = ep + 1
            start_gan = 0
        else:
            start_init = n_epoch_init
            start_gan = ep + 1
    else:
        stage = "init"
        print("[CKPT] No checkpoint found. Starting from scratch.")

    # -----------------------
    # Stage 1: pretrain G
    # -----------------------
    if start_init < n_epoch_init:
        print(f"[TRAIN] Stage=init, epochs {start_init} -> {n_epoch_init-1}")
        try:
            G.train()
            for epoch in range(start_init, n_epoch_init):
                pbar = tqdm(train_loader, desc=f"Init {epoch}/{n_epoch_init-1}")
                for lr_img, hr_img in pbar:
                    lr_img = lr_img.to(device, non_blocking=True)
                    hr_img = hr_img.to(device, non_blocking=True)

                    sr = G(lr_img)
                    loss = mse(sr, hr_img)

                    opt_g.zero_grad(set_to_none=True)
                    loss.backward()
                    opt_g.step()

                    pbar.set_postfix(mse=float(loss))

                # save
                save_checkpoint_pre(CHECKPOINT_DIR, epoch, "init", G, D, opt_g, opt_d)

        except KeyboardInterrupt:
            print("\n[TRAIN] Interrupted in init stage, saving checkpoint...")
            save_checkpoint_pre(CHECKPOINT_DIR, epoch, "init", G, D, opt_g, opt_d)
            raise

    # -----------------------
    # Stage 2: GAN training
    # -----------------------
    print(f"[TRAIN] Stage=gan, epochs {start_gan} -> {n_epoch_gan-1}")
    try:
        for epoch in range(start_gan, n_epoch_gan):
            G.train()
            D.train()

            pbar = tqdm(train_loader, desc=f"GAN {epoch}/{n_epoch_gan-1}")
            for lr_img, hr_img in pbar:
                lr_img = lr_img.to(device, non_blocking=True)
                hr_img = hr_img.to(device, non_blocking=True)

                # ---- train D ----
                with torch.no_grad():
                    fake = G(lr_img)

                logits_real = D(hr_img)
                logits_fake = D(fake.detach())

                label_real = torch.ones_like(logits_real)
                label_fake = torch.zeros_like(logits_fake)

                d_loss = bce(logits_real, label_real) + bce(logits_fake, label_fake)

                opt_d.zero_grad(set_to_none=True)
                d_loss.backward()
                opt_d.step()

                # ---- train G ----
                fake = G(lr_img)
                logits_fake = D(fake)

                # perceptual
                feat_fake = VGG(fake)
                feat_real = VGG(hr_img)

                mse_loss = mse(fake, hr_img)
                vgg_loss = mse(feat_fake, feat_real)
                gan_loss = bce(logits_fake, torch.ones_like(logits_fake))

                # match your TLX weights
                g_loss = mse_loss + 2e-6 * vgg_loss + 1e-3 * gan_loss

                opt_g.zero_grad(set_to_none=True)
                g_loss.backward()
                opt_g.step()

                pbar.set_postfix(
                    d=float(d_loss), g=float(g_loss),
                    mse=float(mse_loss), vgg=float(vgg_loss), gan=float(gan_loss)
                )

            # save checkpoint
            if epoch % save_every == 0:
                save_checkpoint(CHECKPOINT_DIR, epoch, "gan", G, D, opt_g, opt_d)

            # quick val sample
            if epoch % save_every == 0:
                G.eval()
                with torch.no_grad():
                    lr_v, hr_v = next(iter(val_loader))
                    lr_v = lr_v.to(device)
                    hr_v = hr_v.to(device)
                    sr_v = G(lr_v)
                    out_path = os.path.join(SAMPLE_DIR, f"epoch_{epoch:06d}.png")
                    save_grid(lr_v.cpu(), sr_v.cpu(), hr_v.cpu(), out_path, nrow=4)
            
            if epoch % save_every == 0:
                avg_psnr, avg_ssim = validate_psnr_ssim(G, val_loader, device, use_y=True, max_batches=50)
                print(f"[VAL] epoch={epoch}  PSNR={avg_psnr:.2f} dB  SSIM={avg_ssim:.4f}")

    except KeyboardInterrupt:
        print("\n[TRAIN] Interrupted in gan stage, saving checkpoint...")
        save_checkpoint(CHECKPOINT_DIR, epoch, "gan", G, D, opt_g, opt_d)
        raise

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

@torch.no_grad()
def sr_infer_image_with_metrics(
    lr_path: str,
    out_path: str,
    ckpt_path: str,
    hr_path: str = None,          # <- 传入HR图片文件路径就会计算PSNR/SSIM
    device: str = "cuda",
    scale: int = 4,
    use_y: bool = True,           # <- SR常用：Y通道评估
):
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device}")

    # 1) load model
    G = SRGAN_G(scale=scale).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    if "G" in ckpt:
        G.load_state_dict(ckpt["G"])
    else:
        G.load_state_dict(ckpt)
    G.eval()

    # 2) load LR
    lr_img = Image.open(lr_path).convert("RGB")
    lr_t = _img_to_tensor_minus1_1_pil(lr_img).to(device)

    # 3) forward
    sr_t = G(lr_t)                       # [-1,1]
    sr_img = _tensor_minus1_1_to_pil(sr_t.cpu())

    # 4) save SR
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    sr_img.save(out_path)
    print(f"[SAVE] {out_path}")

    # 5) metrics (optional)
    if hr_path is not None:
        hr_img = Image.open(hr_path).convert("RGB")

        # 保证尺寸一致（DIV2K通常天然一致；这里防一手）
        if hr_img.size != sr_img.size:
            hr_img = hr_img.resize(sr_img.size, Image.BICUBIC)

        # PIL -> tensor [-1,1] -> [0,1]
        hr_t = _img_to_tensor_minus1_1_pil(hr_img).to(device)
        sr01 = _to_01(sr_t)
        hr01 = _to_01(hr_t)

        if use_y:
            sr_eval = _rgb_to_y(sr01)
            hr_eval = _rgb_to_y(hr01)
        else:
            sr_eval = sr01
            hr_eval = hr01

        p = psnr_torch(sr_eval, hr_eval)
        s = ssim_torch(sr_eval, hr_eval)
        print(f"[METRIC] PSNR={p:.4f} dB  SSIM={s:.6f}  (use_y={use_y})")

        return p, s

    return None

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    # set_seed(42)

    # # change these paths to yours
    # train_hr = "./dataset/DIV2K/DIV2K_train_HR"
    # train_lr = "./dataset/DIV2K/DIV2K_train_LR_bicubic/X4"
    # val_hr = "./dataset/DIV2K/DIV2K_valid_HR"
    # val_lr = "./dataset/DIV2K/DIV2K_valid_LR_bicubic/X4"

    # train_srgan(
    #     train_hr_dir=train_hr,
    #     train_lr_x4_dir=train_lr,
    #     val_hr_dir=val_hr,
    #     val_lr_x4_dir=val_lr,
    #     batch_size=8,
    #     n_epoch_init=100,
    #     n_epoch_gan=2000,
    #     lr_g=1e-4,
    #     lr_d=5e-5,
    #     save_every=5,
    #     device="cuda",
    # )
    ckpt = "./checkpoints-srgan/srgan_gan_epoch_000600.pth"
    lr_img = "dataset/DIV2K/DIV2K_valid_LR_bicubic/X4/0801x4.png"
    hr_img = "dataset/DIV2K/DIV2K_valid_HR/0801.png"
    out_img = "./sr_out_0801_gan_1.png"

    sr_infer_image_with_metrics(
        lr_path=lr_img,
        out_path=out_img,
        ckpt_path=ckpt,
        hr_path=hr_img,
        device="cuda",
        scale=4,
        use_y=True,
    )