import os
from glob import glob

import torch
from torch.utils.data import Dataset
from util import img_to_tensor_minus1_1
from PIL import Image

SCALE = 4
LR_CROP = 96                 # 低分辨率切片尺寸 (LR patch)
HR_CROP = LR_CROP * SCALE    # 高分辨率切片尺寸 (HR patch)


class DIV2KPairedDataset(Dataset):
    def __init__(self, hr_dir: str, lr_dir_x4: str, train: bool = True):
        self.hr_dir = hr_dir
        self.lr_dir = lr_dir_x4
        self.train = train

        # 扫描 HR 目录中的所有图片
        self.hr_paths = sorted(glob(os.path.join(hr_dir, "*.png"))) + sorted(glob(os.path.join(hr_dir, "*.jpg")))
        if not self.hr_paths:
            raise FileNotFoundError(f"No images found in HR dir: {hr_dir}")

        # 构建 HR 和 LR 的映射关系
        self.keys = []
        self.hr_map = {}
        self.lr_map = {}
        for hp in self.hr_paths:
            base = os.path.splitext(os.path.basename(hp))[0]  # 例如 "0001"
            # DIV2K 官方 LR 命名通常为 "0001x4.png"
            lr_candidate = os.path.join(lr_dir_x4, f"{base}x4.png")
            if not os.path.exists(lr_candidate):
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
                f"Could not match HR/LR pairs. Check naming in {lr_dir_x4}"
            )

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        k = self.keys[idx]
        hr = Image.open(self.hr_map[k]).convert("RGB")
        lr = Image.open(self.lr_map[k]).convert("RGB")

        if self.train:
            # 1. 随机对齐裁剪 (Random Aligned Crop)
            lr_w, lr_h = lr.size
            if lr_w < LR_CROP or lr_h < LR_CROP:
                # 如果原图尺寸不足，则进行插值放大作为保底方案
                lr = lr.resize((max(lr_w, LR_CROP), max(lr_h, LR_CROP)), Image.BICUBIC)
                hr = hr.resize((lr.size[0] * SCALE, lr.size[1] * SCALE), Image.BICUBIC)
                lr_w, lr_h = lr.size

            x = torch.randint(0, lr_w - LR_CROP + 1, (1,)).item()
            y = torch.randint(0, lr_h - LR_CROP + 1, (1,)).item()

            lr_patch = lr.crop((x, y, x + LR_CROP, y + LR_CROP))
            hr_patch = hr.crop((x * SCALE, y * SCALE, (x + LR_CROP) * SCALE, (y + LR_CROP) * SCALE))

            # --- 改进后的数据增强部分 ---

            # 2. 随机水平翻转
            if torch.rand(1).item() < 0.5:
                lr_patch = lr_patch.transpose(Image.FLIP_LEFT_RIGHT)
                hr_patch = hr_patch.transpose(Image.FLIP_LEFT_RIGHT)

            # 3. 随机垂直翻转
            if torch.rand(1).item() < 0.5:
                lr_patch = lr_patch.transpose(Image.FLIP_TOP_BOTTOM)
                hr_patch = hr_patch.transpose(Image.FLIP_TOP_BOTTOM)

            # 4. 随机 90/180/270 度旋转
            # 通过随机旋转可以增强模型处理不规则纹理的能力
            rot_times = torch.randint(0, 4, (1,)).item()
            if rot_times > 0:
                # Image.ROTATE_90 = 2, 180 = 3, 270 = 4 (注意 PIL 枚举值)
                # 简单起见可以使用 transpose
                for _ in range(rot_times):
                    lr_patch = lr_patch.transpose(Image.ROTATE_90)
                    hr_patch = hr_patch.transpose(Image.ROTATE_90)
        else:
            # 验证集：使用中心裁剪以保证结果可重复
            lr_w, lr_h = lr.size
            x = max((lr_w - LR_CROP) // 2, 0)
            y = max((lr_h - LR_CROP) // 2, 0)
            lr_patch = lr.crop((x, y, x + LR_CROP, y + LR_CROP))
            hr_patch = hr.crop((x * SCALE, y * SCALE, (x + LR_CROP) * SCALE, (y + LR_CROP) * SCALE))

        # 将图片转换为 [-1, 1] 范围的 Tensor
        lr_t = img_to_tensor_minus1_1(lr_patch)
        hr_t = img_to_tensor_minus1_1(hr_patch)
        return lr_t, hr_t