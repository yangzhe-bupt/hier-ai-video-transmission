# Full-frame preprocessing restored verbatim from the original single-video experiment.
import cv2
import torch

def frames_to_full_gop(frames, canvas_size=256):
    """保留完整画面：一致等比例缩放，再补边到正方形。

    返回：
        gop：[1,T,3,S,S]，RGB、float32、范围[0,1]。
        valid_mask：[1,1,1,S,S]，True表示原始画面，False表示补边。
        info：原图尺寸、缩放尺寸和补边位置。

    有效区域mask用于排除补边，与True表示缺失的丢包mask用途不同。
    全部帧使用相同几何变换，保留帧间位置关系。
    """
    if not frames:
        raise ValueError("帧列表不能为空")
    if not isinstance(canvas_size, int) or canvas_size <= 0:
        raise ValueError("画布尺寸必须为正整数")

    height, width, channels = frames[0].shape
    if channels != 3:
        raise ValueError("需要三通道BGR视频帧")
    for frame in frames:
        if frame.shape != (height, width, channels):
            raise ValueError("各帧原始尺寸必须一致")

    # 使长边不超过画布边长，不拉伸图像比例。
    scale = min(canvas_size / height, canvas_size / width)
    new_height = min(canvas_size, max(1, round(height * scale)))
    new_width = min(canvas_size, max(1, round(width * scale)))

    # 图像居中；奇数个补边像素时，额外像素分给下侧或右侧。
    top = (canvas_size - new_height) // 2
    left = (canvas_size - new_width) // 2
    bottom = canvas_size - new_height - top
    right = canvas_size - new_width - left
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR

    tensor_frames = []
    for frame in frames:
        resized = cv2.resize(
            frame, (new_width, new_height), interpolation=interpolation
        )
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right,
            borderType=cv2.BORDER_CONSTANT, value=(0, 0, 0),
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).float() / 255.0
        tensor_frames.append(tensor.permute(2, 0, 1))

    gop = torch.stack(tensor_frames).unsqueeze(0)

    # 单例时间维和通道维可广播到整个GOP。
    valid_mask = torch.zeros(
        1, 1, 1, canvas_size, canvas_size, dtype=torch.bool
    )
    valid_mask[
        :, :, :, top:top + new_height, left:left + new_width
    ] = True

    info = {
        "original_hw": (height, width),
        "resized_hw": (new_height, new_width),
        "padding_tblr": (top, bottom, left, right),
    }
    return gop, valid_mask, info
