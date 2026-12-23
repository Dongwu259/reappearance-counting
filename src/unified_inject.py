"""M2-1 统一 token 流注入：单视频 + 虚拟帧行（DESIGN.md §5.7）。

与 M1（src/omni_inject.py，双视频呈现）的区别：
  - 会话只有一个 <video>（原始视频），快流 token 以"虚拟帧行"混排进该视频的
    token 流内部——消除双视频呈现代价（TempCompass 61%→37% 的元凶）
  - 代理视频不再进 processor/会话，由连接器直接解码（forward_windows）

四处协同修改（对齐 modeling_qwen2_5_omni.py）：
  1. video_grid_thw: T += V（虚拟行与真实行交织）
  2. input_ids: 锚行 video_pad 之后插入 tpr 个 video_pad（attention/labels 同步）
  3. get_llm_pos_ids_for_vision 补丁：t_index 换成按行预计算数组——虚拟行 t =
     锚行 t（保证与 2s 分块交错逻辑自洽；时间误差 ≤ spg/2）
  4. get_video_features 补丁：真实行块走原视觉塔，虚拟行零块替换为
     FastFlowConnector.forward_windows 输出，按行序交织后返回

关键不变量：video token 序列顺序（input_ids）== 行序（grid）== 特征序（拼接顺序），
get_chunked_index 按位置值分块时三者自然对齐；音频路径完全不受影响。
"""
import torch


@torch.no_grad()
def extend_inputs(inputs, video_pad_id: int, window_s: float = 4.0,
                  max_virtual: int = 8) -> dict:
    """扩展 processor 输出（单视频），就地写入虚拟行。返回布局 dict。

    inputs 需含: input_ids(1,L) attention_mask(1,L) pixel_values_videos(P,C)
                 video_grid_thw(1,3) video_second_per_grid(1,)
    """
    T, H, W = inputs["video_grid_thw"][0].tolist()
    spg = float(inputs["video_second_per_grid"][0])   # 每真实行秒数
    tpr = (H // 2) * (W // 2)                         # 每行 LLM token 数（spatial merge 2×2）
    ppr = H * W                                       # 每行 patch 数
    dur = T * spg
    V = max(1, min(max_virtual, round(dur / window_s), T))
    # 窗中心 → 锚行（该窗中心时间所在真实行），去重保序
    anchors = sorted({min(T - 1, int((v + 0.5) * dur / V / spg)) for v in range(V)})
    anchor_set = set(anchors)
    V = len(anchors)

    # 行序与每行 t 值（真实行 t 与原实现一致：k*spg*25）
    real_t = [round(k * spg * 25) for k in range(T)]
    seq, row_t = [], []
    for r in range(T):
        seq.append(("real", r))
        row_t.append(real_t[r])
        if r in anchor_set:
            seq.append(("virt", r))                   # r = 锚行
            # 虚拟行 t 不与锚行重合（RoPE 相位零差异会让注意力"顶替"真实帧行），
            # 同 2s 块内偏移 ±12（≈0.5s），不跨块以保证分块交错逻辑一致
            t_off = 12 if real_t[r] % 50 + 12 < 50 else -12
            row_t.append(real_t[r] + t_off)

    # --- input_ids / attention_mask：锚行第 tpr 个 video_pad 之后插 tpr 个 ---
    ids = inputs["input_ids"]
    pad_mask = ids[0] == video_pad_id
    pad_pos = pad_mask.nonzero().flatten().tolist()
    assert len(pad_pos) == T * tpr, f"video_pad 数不符: {len(pad_pos)} != {T*tpr}"
    ins_after = {(a + 1) * tpr - 1 for a in anchors}   # 第 k 个 video_pad（0 基）
    new_ids, new_attn, new_labels = [], [], []
    am = inputs["attention_mask"]
    labels = inputs.get("labels")
    # 从后往前搬运，遇到插入点补 tpr 个 pad（attention=1，labels=-100）
    tail = ids.shape[1]
    for occ in range(len(pad_pos) - 1, -1, -1):
        pos = pad_pos[occ]
        seg = ids[0, pos + 1:tail]
        new_ids.insert(0, seg)
        new_attn.insert(0, am[0, pos + 1:tail])
        if labels is not None:
            new_labels.insert(0, labels[0, pos + 1:tail])
        new_ids.insert(0, ids[0, pos:pos + 1])
        new_attn.insert(0, am[0, pos:pos + 1])
        if labels is not None:
            new_labels.insert(0, labels[0, pos:pos + 1])
        if occ in ins_after:
            new_ids.insert(0, torch.full((tpr,), video_pad_id, dtype=ids.dtype))
            new_attn.insert(0, torch.ones(tpr, dtype=am.dtype))
            if labels is not None:
                new_labels.insert(0, torch.full((tpr,), -100, dtype=labels.dtype))
        tail = pos
    if tail > 0:
        new_ids.insert(0, ids[0, :tail])
        new_attn.insert(0, am[0, :tail])
        if labels is not None:
            new_labels.insert(0, labels[0, :tail])
    inputs["input_ids"] = torch.cat(new_ids).unsqueeze(0)
    inputs["attention_mask"] = torch.cat(new_attn).unsqueeze(0)
    if labels is not None:
        inputs["labels"] = torch.cat(new_labels).unsqueeze(0)

    # --- pixel_values_videos：锚行 patch 块后插零块 ---
    pv = inputs["pixel_values_videos"]
    blocks = list(torch.split(pv, ppr, dim=0))
    out_blocks, vi = [], 0
    for r in range(T):
        out_blocks.append(blocks[r])
        if r in anchor_set:
            out_blocks.append(torch.zeros(ppr, pv.shape[1], dtype=pv.dtype))
            vi += 1
    inputs["pixel_values_videos"] = torch.cat(out_blocks, dim=0)
    inputs["video_grid_thw"][0][0] = T + V

    return {
        "T": T, "H": H, "W": W, "V": V, "tpr": tpr, "ppr": ppr,
        "anchors": anchors, "seq": seq,
        "real_rows": [i for i, (k, _) in enumerate(seq) if k == "real"],
        "virt_rows": [i for i, (k, _) in enumerate(seq) if k == "virt"],
        "row_t": torch.tensor(row_t, dtype=torch.long),  # CPU：原实现对 t_index 走 torch.Tensor()
    }


def install_unified_fast_flow(model, connector, proxy_of_sample, layout_of_sample):
    """patch get_video_features + get_llm_pos_ids_for_vision。

    proxy_of_sample / layout_of_sample: () -> 值，训练/评测循环中每样本更新。
    """
    state = {"proxy": None, "layout": None}
    orig_vf = model.get_video_features
    orig_pos = model.get_llm_pos_ids_for_vision

    def patched_pos(start_idx, vision_idx, spatial_merge_size, t_index, grid_hs, grid_ws):
        if state["layout"] is not None and vision_idx == 0:
            t_index = state["layout"]["row_t"]  # 已与扩展后 grid 行数一致
        return orig_pos(start_idx, vision_idx, spatial_merge_size, t_index,
                        grid_hs, grid_ws)

    def patched_vf(pixel_values, video_grid_thw, return_dict=True, **kw):
        lay = state["layout"]
        if (lay is None or video_grid_thw.shape[0] != 1
                or int(video_grid_thw[0][0]) != lay["T"] + lay["V"]):
            return orig_vf(pixel_values, video_grid_thw, return_dict=return_dict, **kw)
        blocks = list(torch.split(pixel_values, lay["ppr"], dim=0))   # T+V 块
        real_pixels = torch.cat([blocks[i] for i in lay["real_rows"]], dim=0)
        out = orig_vf(real_pixels,
                      video_grid_thw.new_tensor([[lay["T"], lay["H"], lay["W"]]]),
                      return_dict=True, **kw)
        feats = out.pooler_output
        feats = feats if isinstance(feats, list) else [feats]
        real_rows = torch.split(feats[0], lay["tpr"], dim=0)          # T 块
        fast = connector.forward_windows(state["proxy"], lay["V"], lay["tpr"],
                                         device=pixel_values.device,
                                         dtype=pixel_values.dtype)
        if state.get("zero_fast"):  # 消融对照：零特征（定位"内容分心" vs "token/位置本身"）
            fast = torch.zeros_like(fast)
        virt_rows = torch.split(fast, lay["tpr"], dim=0)              # V 块
        merged, ri, vi = [], 0, 0
        for kind, _ in lay["seq"]:
            if kind == "real":
                merged.append(real_rows[ri]); ri += 1
            else:
                merged.append(virt_rows[vi]); vi += 1

        class _Wrap:
            pass

        w = _Wrap()
        w.pooler_output = [torch.cat(merged, dim=0)]
        return w

    model.get_video_features = patched_vf
    model.get_llm_pos_ids_for_vision = patched_pos

    def uninstall():
        model.get_video_features = orig_vf
        model.get_llm_pos_ids_for_vision = orig_pos

    return uninstall, state
