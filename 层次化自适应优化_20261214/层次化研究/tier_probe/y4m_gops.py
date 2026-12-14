"""最小 YUV4:2:0 8bit y4m 帧迭代器 -> [1,4,3,256,256] GOP，供三档实验用。

只实现 C420jpeg 平面格式；逐帧读 Y/U/V，cv2 转 RGB，256x256 中心裁剪（与 trained codec 训练口径一致）。
不修改源文件。
"""
from pathlib import Path
import cv2
import numpy as np
import torch


def y4m_gops(path, count, gop=4, crop=256):
    with open(path, "rb") as f:
        header = f.readline()
        if not header.startswith(b"YUV4MPEG2"):
            raise ValueError("not y4m")
        parts = header.decode("latin1").split()
        # y4m 字段形如 W1280 H720 F60:1，取值是标签后的字符串
        tag2val = {p[:1]: p[1:] for p in parts[1:]}
        W = int(tag2val["W"]); H = int(tag2val["H"])
        if "C420jpeg" not in header.decode("latin1"):
            raise ValueError("only C420jpeg supported")
        ysize = W * H; csize = (W // 2) * (H // 2)
        frame_bytes = ysize + 2 * csize
        for g in range(count):
            frames = []
            for t in range(gop):
                tag = f.readline()
                if not tag.startswith(b"FRAME"):
                    break
                buf = f.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                y = np.frombuffer(buf[:ysize], np.uint8).reshape(H, W)
                u = np.frombuffer(buf[ysize:ysize+csize], np.uint8).reshape(H//2, W//2)
                v = np.frombuffer(buf[ysize+csize:frame_bytes], np.uint8).reshape(H//2, W//2)
                yuv = np.concatenate([y[:, :, None],
                                      np.repeat(np.repeat(u, 2, 0), 2, 1)[:, :, None],
                                      np.repeat(np.repeat(v, 2, 0), 2, 1)[:, :, None]], axis=2)
                rgb = cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)
                top, left = (H - crop) // 2, (W - crop) // 2
                crop_rgb = rgb[top:top+crop, left:left+crop]
                frames.append(torch.from_numpy(crop_rgb.copy()).permute(2, 0, 1).float() / 255)
            if not frames:
                break
            actual = len(frames)
            frames.extend([frames[-1]] * (gop - actual))
            yield torch.stack(frames).unsqueeze(0), actual
