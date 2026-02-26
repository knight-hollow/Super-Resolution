import torch
import torch.nn as nn
from util import tensor_minus1_1_to_0_1

import torchvision


class VGG19_Pool4(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1).features
        # output after pool4 => features[:28]
        self.slice = nn.Sequential(*list(vgg.children())[:28]).eval()
        for p in self.parameters():
            p.requires_grad = False

        # ImageNet normalization
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x_minus1_1: torch.Tensor):
        x = tensor_minus1_1_to_0_1(x_minus1_1)  # [0,1]
        x = (x - self.mean) / self.std
        return self.slice(x)
    

class VGG19_Feature(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1).features
        # 使用第 34 层卷积（ReLU5_4 之前），这比 Pool4 能提供更精细的特征梯度
        self.slice = nn.Sequential(*list(vgg.children())[:35]).eval()
        for p in self.parameters():
            p.requires_grad = False

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x_minus1_1: torch.Tensor):
        x = tensor_minus1_1_to_0_1(x_minus1_1)
        x = (x - self.mean) / self.std
        return self.slice(x)