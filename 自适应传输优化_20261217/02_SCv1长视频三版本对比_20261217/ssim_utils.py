"""标准 SSIM（Wang et al. 2004），只用 torch，无 skimage 依赖。

实现要点（与 skimage.metrics.structural_similarity 的 gaussian 路径等价）：
- 11x11 高斯窗 sigma=1.5，用 conv2d 做局部统计。
- C1=(0.01*L)^2, C2=(0.03*L)^2，L=1（图像范围 [0,1]）。
- 逐帧返回标量；对完全相同的图应≈1.0（自检）。
"""
import torch
import torch.nn.functional as F


def _gaussian_kernel(win=11, sigma=1.5, channels=3):
    import math
    x = torch.arange(win, dtype=torch.float32) - (win - 1) / 2.0
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    k2d = g[:, None] * g[None, :]
    k = k2d.expand(channels, 1, win, win).contiguous()
    return k


def ssim_map(img1, img2, L=1.0, win=11, sigma=1.5):
    """img1/img2: [C,H,W] in [0,1]. 返回 [H,W] SSIM map。"""
    c = img1.shape[0]
    k = _gaussian_kernel(win, sigma, c).to(img1.device)
    pad = win // 2
    def filt(x):
        return F.conv2d(x.unsqueeze(0), k, padding=pad, groups=c).squeeze(0)
    mu1, mu2 = filt(img1), filt(img2)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sig1_sq = filt(img1 * img1) - mu1_sq
    sig2_sq = filt(img2 * img2) - mu2_sq
    sig12 = filt(img1 * img2) - mu1_mu2
    C1 = (0.01 * L) ** 2
    C2 = (0.03 * L) ** 2
    ssim = ((2 * mu1_mu2 + C1) * (2 * sig12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sig1_sq + sig2_sq + C2)
    )
    return ssim


def ssim(img1, img2, L=1.0):
    return ssim_map(img1, img2, L).mean().item()


if __name__ == "__main__":
    torch.manual_seed(0)
    a = torch.rand(3, 256, 256)
    print("self SSIM (expect ~1.0):", round(ssim(a, a), 6))
    print("noise SSIM (expect <1):", round(ssim(a, (a + 0.1 * torch.randn_like(a)).clamp(0, 1)), 6))
