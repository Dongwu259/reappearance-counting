"""Omni 快流注入补丁：monkeypatch thinker.get_video_features。

原理（对齐 modeling_qwen2_5_omni.py 的 forward）：
  - 会话含两个视频：[原始视频, 快流代理视频]，processor 原生处理两者的 token 布局/RoPE
  - forward 内 `video_embeds = self.get_video_features(pixel_values_videos, video_grid_thw, ...).pooler_output`
    随后 `torch.cat(video_embeds, dim=0)` 并 masked_scatter 进各视频的 vision 占位符
  - 本补丁：视频 0（原始）走冻结视觉塔；视频 1（代理）走 FastFlowConnector
    → 梯度经 masked_scatter 直达连接器，序列长度与位置编码全程不受干扰
"""
import torch


def install_fast_flow(model, connector, proxy_path_of_sample):
    """patch model.get_video_features。

    proxy_path_of_sample: () -> str，返回当前样本的代理视频路径（训练/评测循环中更新）。
    """
    orig = model.get_video_features

    def patched(pixel_values, video_grid_thw, return_dict=True, **kw):
        counts = video_grid_thw.prod(dim=1).long()  # 每个视频的 patch 数
        if len(counts) < 2:                         # 没有代理视频，走原路径
            return orig(pixel_values, video_grid_thw, return_dict=return_dict, **kw)
        c0 = int(counts[0])
        out0 = orig(pixel_values[:c0], video_grid_thw[:1], return_dict=True, **kw)
        n_tokens_proxy = int(counts[1]) // 4        # spatial_merge=2 → /4
        fast = connector(proxy_path_of_sample(), n_tokens_proxy,
                         device=pixel_values.device, dtype=pixel_values.dtype)
        feats0 = out0.pooler_output
        feats0 = feats0 if isinstance(feats0, list) else [feats0]

        class _Wrap:
            pass

        w = _Wrap()
        w.pooler_output = feats0 + [fast]
        return w

    model.get_video_features = patched
    return lambda: setattr(model, "get_video_features", orig)  # 卸载器
