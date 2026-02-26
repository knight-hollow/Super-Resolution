import os
from glob import glob

import torch
from torch.utils.data import Dataset
from util import img_to_tensor_minus1_1
from PIL import Image

SCALE = 4
LR_CROP = 96                 # LR patch
HR_CROP = LR_CROP * SCALE    # HR patch


class DIV2KPairedDataset(Dataset):
    def __init__(self, hr_dir: str, lr_dir_x4: str, train: bool = True):
        self.hr_dir = hr_dir
        self.lr_dir = lr_dir_x4
        self.train = train

        self.hr_paths = sorted(glob(os.path.join(hr_dir, "*.png"))) + sorted(glob(os.path.join(hr_dir, "*.jpg")))
        if not self.hr_paths:
            raise FileNotFoundError(f"No images found in HR dir: {hr_dir}")

        # build mapping: "0001" -> hr_path ; lr expected "0001x4.png"
        self.keys = []
        self.hr_map = {}
        self.lr_map = {}
        for hp in self.hr_paths:
            base = os.path.splitext(os.path.basename(hp))[0]  # "0001"
            lr_candidate = os.path.join(lr_dir_x4, f"{base}x4.png")
            if not os.path.exists(lr_candidate):
                # some DIV2K packs use .jpg
                lr_candidate_jpg = os.path.join(lr_dir_x4, f"{base}x4.jpg")
                if os.path.exists(lr_candidate_jpg):
                    lr_candidate = lr_candidate_jpg
                else:
                    continue
            self.keys.append(base)
            self.hr_map[base] = hp
            self.lr_map[base] = lr_candidate

        if not self.keys:
            raise FileNotFoundError(
                f"Could not match HR/LR pairs. Check naming like 0001.png + 0001x4.png in {lr_dir_x4}"
            )

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        k = self.keys[idx]
        hr = Image.open(self.hr_map[k]).convert("RGB")
        lr = Image.open(self.lr_map[k]).convert("RGB")

        if self.train:
            # random aligned crop: crop on LR then map to HR
            lr_w, lr_h = lr.size
            if lr_w < LR_CROP or lr_h < LR_CROP:
                # fallback resize
                lr = lr.resize((max(lr_w, LR_CROP), max(lr_h, LR_CROP)), Image.BICUBIC)
                hr = hr.resize((lr.size[0] * SCALE, lr.size[1] * SCALE), Image.BICUBIC)
                lr_w, lr_h = lr.size

            x = torch.randint(0, lr_w - LR_CROP + 1, (1,)).item()
            y = torch.randint(0, lr_h - LR_CROP + 1, (1,)).item()

            lr_patch = lr.crop((x, y, x + LR_CROP, y + LR_CROP))
            hr_patch = hr.crop((x * SCALE, y * SCALE, (x + LR_CROP) * SCALE, (y + LR_CROP) * SCALE))

            # random horizontal flip
            if torch.rand(1).item() < 0.5:
                lr_patch = lr_patch.transpose(Image.FLIP_LEFT_RIGHT)
                hr_patch = hr_patch.transpose(Image.FLIP_LEFT_RIGHT)
        else:
            # val: center crop (aligned) to stable size
            lr_w, lr_h = lr.size
            x = max((lr_w - LR_CROP) // 2, 0)
            y = max((lr_h - LR_CROP) // 2, 0)
            lr_patch = lr.crop((x, y, x + LR_CROP, y + LR_CROP))
            hr_patch = hr.crop((x * SCALE, y * SCALE, (x + LR_CROP) * SCALE, (y + LR_CROP) * SCALE))

        lr_t = img_to_tensor_minus1_1(lr_patch)
        hr_t = img_to_tensor_minus1_1(hr_patch)
        return lr_t, hr_t