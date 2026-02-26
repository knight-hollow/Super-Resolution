import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, c: int, res_scale: float = 0.2):
        super().__init__()
        self.res_scale = res_scale
        # 移除 BatchNorm2d，改用更稳健的 LeakyReLU
        self.block = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c, c, 3, 1, 1),
        )

    def forward(self, x):
        # 引入残差缩放，有助于在移除 BN 后保持训练稳定
        return x + self.block(x) * self.res_scale


class UpsampleBlock(nn.Module):
    def __init__(self, c: int, scale: int = 2):
        super().__init__()
        self.conv = nn.Conv2d(c, c * (scale ** 2), 3, 1, 1)
        self.ps = nn.PixelShuffle(scale)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        return self.act(self.ps(self.conv(x)))


class SRGAN_G(nn.Module):
    def __init__(self, in_ch=3, base=64, n_res=16, scale=4):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, base, 9, 1, 4),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.res = nn.Sequential(*[ResidualBlock(base) for _ in range(n_res)])
        # 这里的卷积层也移除了 BN
        self.mid = nn.Conv2d(base, base, 3, 1, 1)
        
        up_blocks = []
        for _ in range(int(scale).bit_length() - 1):
            up_blocks.append(UpsampleBlock(base, scale=2))
        self.up = nn.Sequential(*up_blocks)
        self.tail = nn.Conv2d(base, in_ch, 9, 1, 4)

    def forward(self, x):
        x0 = self.head(x)
        xr = self.res(x0)
        xm = self.mid(xr)
        x = x0 + xm
        x = self.up(x)
        # 输出保持在 [-1, 1]
        return torch.tanh(self.tail(x))


class SRGAN_D(nn.Module):
    def __init__(self, in_ch=3, base=64):
        super().__init__()
        def block(c_in, c_out, k=3, s=1, p=1, bn=True):
            layers = [nn.Conv2d(c_in, c_out, k, s, p)]
            if bn: layers.append(nn.BatchNorm2d(c_out))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        layers = []
        layers += block(in_ch, base, bn=False)
        layers += block(base, base, s=2)
        layers += block(base, base * 2)
        layers += block(base * 2, base * 2, s=2)
        layers += block(base * 2, base * 4)
        layers += block(base * 4, base * 4, s=2)
        layers += block(base * 4, base * 8)
        layers += block(base * 8, base * 8, s=2)
        self.features = nn.Sequential(*layers)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(base * 8 * 6 * 6, 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, 1),
        )

    def forward(self, x):
        return self.classifier(self.features(x))