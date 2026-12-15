"""ResNet grid encoder: a fixed-resolution convolutional control for the neural-operator encoders
of train_dual_gno.py (not an operator: its 3x3 kernels are tied to the grid spacing).

    h = Lift(x);  h = h + Conv_d(GELU(Conv_d(GELU(h))))  per block, d = dilation;  z = Proj(h)

Full resolution throughout (no down-sampling), replicate padding (the regional domain is not
periodic). The dilations cycle through 1, 2, 4, 8, so four blocks see +-30 cells (~75 km on the
2.5 km grid) instead of +-8 cells without dilation. Default PyTorch (random) initialisation.
"""
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, width: int, dilation: int):
        super().__init__()
        self.d = dilation
        self.c1 = nn.Conv2d(width, width, 3, dilation=dilation)
        self.c2 = nn.Conv2d(width, width, 3, dilation=dilation)

    def forward(self, h):
        p = (self.d,) * 4
        r = self.c1(F.pad(F.gelu(h), p, mode="replicate"))
        r = self.c2(F.pad(F.gelu(r), p, mode="replicate"))
        return h + r


class ResNet(nn.Module):
    def __init__(self, n_in: int, n_out: int, width: int = 16, blocks: int = 4, dilations=(1, 2, 4, 8)):
        super().__init__()
        self.lift = nn.Conv2d(n_in, width, 1)
        self.blocks = nn.Sequential(*[ResBlock(width, dilations[i % len(dilations)]) for i in range(blocks)])
        self.proj = nn.Sequential(nn.GELU(), nn.Conv2d(width, n_out, 1))

    def forward(self, x):
        return self.proj(self.blocks(self.lift(x)))
