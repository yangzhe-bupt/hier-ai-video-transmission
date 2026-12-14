"""自实现 MS-SSIM 与 GMSD（torch-only），因 skimage/lpips 缺失。

- MS-SSIM: Wang et al. 2003，5 尺度，权重 [0.0448,0.2856,0.3001,0.2363,0.1333]。
  对比度/结构项以 SSIM map 的均值近似（常见 pytorch 实现口径），标注为自实现近似。
- GMSD: Gradient Magnitude Similarity Deviation，越低越好。用 3x3 差分梯度幅值。
两指标均为离线画质补充，不声称 LPIPS 等价，不声称实时/丢包/1Mbps。
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F


def _gkern(win, sigma, channels, device):
    x = torch.arange(win, dtype=torch.float32, device=device) - (win - 1) / 2.0
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    k2d = g[:, None] * g[None, :]
    return k2d.expand(channels, 1, win, win).contiguous()


def ssim_bmap(img1, img2, L=1.0, win=11, sigma=1.5):
    """img: [B,C,H,W] in [0,1] -> SSIM map [B,C,H,W]."""
    b, c, h, w = img1.shape
    k = _gkern(win, sigma, c, img1.device)
    pad = win // 2
    def filt(x):
        return F.conv2d(x, k, padding=pad, groups=c)
    mu1, mu2 = filt(img1), filt(img2)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sig1_sq = filt(img1 * img1) - mu1_sq
    sig2_sq = filt(img2 * img2) - mu2_sq
    sig12 = filt(img1 * img2) - mu1_mu2
    C1 = (0.01 * L) ** 2
    C2 = (0.03 * L) ** 2
    return ((2 * mu1_mu2 + C1) * (2 * sig12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sig1_sq + sig2_sq + C2))


def ms_ssim(img1, img2, L=1.0, weights=(0.0448, 0.2856, 0.3001, 0.2363, 0.1333)):
    """img: [C,H,W] -> scalar（自实现近似，5 尺度）。"""
    a, b = img1.unsqueeze(0), img2.unsqueeze(0)
    vals = []
    for wgt in weights:
        m = ssim_bmap(a, b, L).mean()
        vals.append(m)
        a = F.avg_pool2d(a, 2)
        b = F.avg_pool2d(b, 2)
    val = 1.0
    for i in range(len(weights) - 1):
        val = val * (vals[i].clamp(min=1e-6) ** weights[i])
    val = val * (vals[-1].clamp(min=1e-6) ** weights[-1])
    return float(val)


def _grad_mag(img):
    """img: [C,H,W] -> 梯度幅值 [C,H,W]，用 torch 差分。"""
    gx = torch.zeros_like(img)
    gy = torch.zeros_like(img)
    gx[:, :, 1:-1] = img[:, :, 2:] - img[:, :, :-2]
    gy[:, 1:-1, :] = img[:, 2:, :] - img[:, :-2, :]
    return torch.sqrt(gx * gx + gy * gy + 1e-12)


def gmsd(img1, img2):
    """img: [C,H,W] -> GMSD 标量（越低越好）。"""
    gm1, gm2 = _grad_mag(img1), _grad_mag(img2)
    eps = 1e-6
    gms = (2 * gm1 * gm2 + eps) / (gm1 * gm1 + gm2 * gm2 + eps)
    return float(gms.std())


if __name__ == "__main__":
    torch.manual_seed(0)
    a = torch.rand(3, 256, 256)
    b = (a + 0.05 * torch.randn_like(a)).clamp(0, 1)
    print("MS-SSIM self", round(ms_ssim(a, a), 6), "noisy", round(ms_ssim(a, b), 6))
    print("GMSD self", round(gmsd(a, a), 6), "noisy", round(gmsd(a, b), 6))
