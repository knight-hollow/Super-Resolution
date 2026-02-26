import os
import re
import json
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from model import SRGAN_G
from datasets import DIV2KPairedDataset
from util import validate_psnr_ssim

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_DIR = "./checkpoints-srgan"


# ------------------------
# load validation dataset
# ------------------------
val_set = DIV2KPairedDataset(
    hr_dir="./dataset/DIV2K/DIV2K_valid_HR",
    lr_dir_x4="./dataset/DIV2K/DIV2K_valid_LR_bicubic/X4",
    train=False
)
val_loader = DataLoader(val_set, batch_size=8, shuffle=False)

# ------------------------
# find checkpoints
# ------------------------
ckpts = sorted(
    [f for f in os.listdir(CKPT_DIR) if f.endswith(".pth") and "srgan_gan" in f]
)

epochs = []
psnr_list = []
ssim_list = []

# ------------------------
# evaluate each checkpoint
# ------------------------
for ckpt_name in ckpts:
    ckpt_path = os.path.join(CKPT_DIR, ckpt_name)

    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    epoch = ckpt["epoch"]

    print(f"[EVAL] Epoch {epoch}")

    G = SRGAN_G(scale=4).to(DEVICE)
    G.load_state_dict(ckpt["G"])
    G.eval()

    psnr, ssim = validate_psnr_ssim(G, val_loader, DEVICE)

    epochs.append(epoch)
    psnr_list.append(psnr)
    ssim_list.append(ssim)

# ------------------------
# plot
# ------------------------
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(epochs, psnr_list, marker='o')
plt.xlabel("Epoch")
plt.ylabel("PSNR (dB)")
plt.title("PSNR vs Epoch")
plt.grid(True)

plt.subplot(1,2,2)
plt.plot(epochs, ssim_list, marker='o', color='orange')
plt.xlabel("Epoch")
plt.ylabel("SSIM")
plt.title("SSIM vs Epoch")
plt.grid(True)

plt.tight_layout()
plt.savefig("psnr_ssim_curve.png", dpi=150)
plt.show()
