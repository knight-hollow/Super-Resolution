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
from vgg import VGG19_Pool4,VGG19_Feature
from datasets import DIV2KPairedDataset
from util import *

from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import numpy as np
import math

 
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
    lr_d: float = 1e-4, # 适当调高 D 的学习率以匹配 RaGAN
    save_every: int = 10,
    device: str = "cuda",
):
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device}")

    # 数据加载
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

    # 初始化模型
    G = SRGAN_G(scale=SCALE).to(device)
    D = SRGAN_D().to(device)
    VGG = VGG19_Feature().to(device) # 使用改进后的特征提取类

    # 损失函数
    mse = nn.MSELoss()
    bce = nn.BCEWithLogitsLoss()

    # 优化器
    opt_g = optim.Adam(G.parameters(), lr=lr_g, betas=(0.9, 0.999))
    opt_d = optim.Adam(D.parameters(), lr=lr_d, betas=(0.9, 0.999))

    # 断点续传逻辑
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
        
        if stage == "init":
            start_init = ep + 1
        else:
            start_init = n_epoch_init
            start_gan = ep + 1
    else:
        stage = "init"

    # -----------------------
    # 阶段 1: 预训练 G (PSNR 导向)
    # -----------------------
    if start_init < n_epoch_init:
        print(f"[TRAIN] Stage=init, epochs {start_init} -> {n_epoch_init-1}")
        G.train()
        for epoch in range(start_init, n_epoch_init):
            pbar = tqdm(train_loader, desc=f"Init {epoch}/{n_epoch_init-1}")
            for lr_img, hr_img in pbar:
                lr_img, hr_img = lr_img.to(device), hr_img.to(device)

                sr = G(lr_img)
                loss = mse(sr, hr_img)

                opt_g.zero_grad(set_to_none=True)
                loss.backward()
                opt_g.step()
                pbar.set_postfix(mse=float(loss))

            save_checkpoint_pre(CHECKPOINT_DIR, epoch, "init", G, D, opt_g, opt_d)

    # -----------------------
    # 阶段 2: GAN 训练 (感知导向 - RaGAN 改进版)
    # -----------------------
    print(f"[TRAIN] Stage=gan, epochs {start_gan} -> {n_epoch_gan-1}")
    for epoch in range(start_gan, n_epoch_gan):
        G.train()
        D.train()

        pbar = tqdm(train_loader, desc=f"GAN {epoch}/{n_epoch_gan-1}")
        for lr_img, hr_img in pbar:
            lr_img, hr_img = lr_img.to(device), hr_img.to(device)

            # ---- 训练判别器 D (RaGAN 逻辑) ----
            opt_d.zero_grad(set_to_none=True)
            
            with torch.no_grad():
                fake = G(lr_img)

            real_out = D(hr_img)
            fake_out = D(fake.detach())

            # RaGAN D Loss: 判断真图是否比假图更真，且假图是否比真图更假
            d_loss_real = bce(real_out - torch.mean(fake_out), torch.ones_like(real_out))
            d_loss_fake = bce(fake_out - torch.mean(real_out), torch.zeros_like(fake_out))
            d_loss = (d_loss_real + d_loss_fake) / 2

            d_loss.backward()
            opt_d.step()

            # ---- 训练生成器 G ----
            opt_g.zero_grad(set_to_none=True)
            
            fake = G(lr_img)
            fake_out_for_g = D(fake)
            real_out_for_g = D(hr_img).detach()

            # RaGAN G GAN Loss
            g_gan_loss = (
                bce(real_out_for_g - torch.mean(fake_out_for_g), torch.zeros_like(real_out_for_g)) +
                bce(fake_out_for_g - torch.mean(real_out_for_g), torch.ones_like(fake_out_for_g))
            ) / 2

            # 感知损失与内容损失
            feat_fake = VGG(fake)
            feat_real = VGG(hr_img)
            
            content_loss = mse(fake, hr_img)
            vgg_loss = mse(feat_fake, feat_real)

            # 权重分配：平衡内容、纹理和对抗性
            # 改进：由于移除了 BN，mse 权重可略微降低，感知损失权重设为 1.0 以增强细节
            g_loss = 1e-2 * content_loss + 1.0 * vgg_loss + 5e-3 * g_gan_loss

            g_loss.backward()
            opt_g.step()

            pbar.set_postfix(
                d=float(d_loss), g=float(g_loss),
                vgg=float(vgg_loss), gan=float(g_gan_loss)
            )

        # 保存与验证
        if epoch % save_every == 0:
            save_checkpoint(CHECKPOINT_DIR, epoch, "gan", G, D, opt_g, opt_d)
            
            G.eval()
            with torch.no_grad():
                # 采样保存
                lr_v, hr_v = next(iter(val_loader))
                sr_v = G(lr_v.to(device))
                out_path = os.path.join(SAMPLE_DIR, f"epoch_{epoch:06d}.png")
                save_grid(lr_v.cpu(), sr_v.cpu(), hr_v.cpu(), out_path)
                
                # 指标计算
                avg_psnr, avg_ssim = validate_psnr_ssim(G, val_loader, device)
                print(f"[VAL] epoch={epoch} PSNR={avg_psnr:.2f}dB SSIM={avg_ssim:.4f}")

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

@torch.no_grad()
def sr_infer_image(
    lr_path: str,
    out_path: str,
    ckpt_path: str,
    device: str = "cuda",
    scale: int = 4,
):
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device}")

    # 1) load model
    G = SRGAN_G(scale=scale).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)

    # 兼容你保存的字典：ckpt["G"] 是 generator state_dict
    if "G" in ckpt:
        G.load_state_dict(ckpt["G"])
    else:
        # 如果你直接保存的是 state_dict（少见，但防一手）
        G.load_state_dict(ckpt)

    G.eval()

    # 2) load image
    lr_img = Image.open(lr_path).convert("RGB")
    lr_t = _img_to_tensor_minus1_1_pil(lr_img).to(device)

    # 3) forward
    sr_t = G(lr_t)

    # 4) save
    sr_img = _tensor_minus1_1_to_pil(sr_t.cpu())
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    sr_img.save(out_path)
    print(f"[SAVE] {out_path}")

def sr_infer_image_with_metrics(
    lr_path: str,
    hr_path: str,          
    out_path: str,
    ckpt_path: str,
    device: str = "cuda",
    scale: int = 4,
):
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device}")

    # -------- load model --------
    G = SRGAN_G(scale=scale).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    G.load_state_dict(ckpt["G"])
    G.eval()

    # -------- load images --------
    lr_img = Image.open(lr_path).convert("RGB")
    #hr_img = Image.open(hr_path).convert("RGB")

    lr_t = _img_to_tensor_minus1_1_pil(lr_img).to(device)
    #hr_t = _img_to_tensor_minus1_1_pil(hr_img).to(device)

    # -------- forward --------
    sr_t = G(lr_t)

    # -------- save SR --------
    sr_img = _tensor_minus1_1_to_pil(sr_t.cpu())
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    sr_img.save(out_path)

    # -------- compute PSNR / SSIM --------
    sr_np = np.array(sr_img).astype(np.float32) / 255.0
    #hr_np = np.array(hr_img).astype(np.float32) / 255.0

    #psnr = peak_signal_noise_ratio(hr_np, sr_np, data_range=1.0)
    #ssim = structural_similarity(
    #     hr_np, sr_np,
    #     channel_axis=2,
    #     data_range=1.0
    # )

    #print(f"[RESULT] PSNR = {psnr:.2f} dB | SSIM = {ssim:.4f}")
    print(f"[SAVE] {out_path}")

    return 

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
    #     lr_d=1e-5,
    #     save_every=5,
    #     device="cuda",
    # )
    ckpt = "./checkpoints-srgan/srgan_gan_epoch_000615.pth"
    val_hr = None
    val_lr = "./test/lq/test2.jpg"
    out_img = "./sr_out_test2_gan.png"


    sr_infer_image_with_metrics(
        lr_path=val_lr,
        hr_path=val_hr,
        out_path=out_img,
        ckpt_path=ckpt,
        device="cuda",
        scale=4,
    )

