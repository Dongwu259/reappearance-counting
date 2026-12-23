#!/usr/bin/env python3
"""torchvision.io.read_video 的 PyAV 替代 shim。

torchvision >= 0.2x 移除了 io.read_video，而 qwen_omni_utils 的 torchvision 后端仍调用它。
install() 会把 PyAV 实现挂回 torchvision.io，接口契约对齐 qwen_omni_utils 的用法：
    video, audio, info = read_video(path, start_pts, end_pts, pts_unit="sec", output_format="TCHW")
    - video: (T, C, H, W) uint8
    - info: {"video_fps": float}
"""
import av
import numpy as np
import torch


def _read_video_pyav(filename, start_pts=0.0, end_pts=None, pts_unit="sec",
                     output_format="TCHW"):
    container = av.open(filename)
    vstream = container.streams.video[0]
    fps = float(vstream.average_rate) if vstream.average_rate else 25.0

    frames = []
    for frame in container.decode(video=0):
        t = float(frame.pts) * float(frame.time_base) if frame.pts is not None else 0.0
        if t < start_pts:
            continue
        if end_pts is not None and t > end_pts:
            break
        arr = frame.to_ndarray(format="rgb24")  # HWC uint8
        t_chw = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        frames.append(t_chw if output_format == "TCHW" else t_chw.permute(1, 2, 0))
    container.close()

    video = torch.stack(frames) if frames else torch.zeros(0, 3, 2, 2, dtype=torch.uint8)

    chunks = []
    try:
        container = av.open(filename)
        for frame in container.decode(audio=0):
            arr = frame.to_ndarray()  # (C, N)
            if arr.ndim == 1:
                arr = arr[None, :]
            chunks.append(torch.from_numpy(arr.copy()).float())
        container.close()
    except (av.error.InvalidDataError, StopIteration, IndexError):
        pass
    audio = torch.cat(chunks, dim=1) if chunks else torch.zeros(1, 0)

    return video, audio, {"video_fps": fps}


def install():
    import torchvision.io as tio
    if not hasattr(tio, "read_video"):
        tio.read_video = _read_video_pyav
        print("[video_shim] 已用 PyAV 实现替换缺失的 torchvision.io.read_video")
