"""一维 RoPE 与 Qwen2-VL 风格的 M-RoPE。q、k 的形状为 (B, H, T, D)。"""

import torch


def _inverse_frequencies(q, base):
    head_dim = q.size(-1)
    if head_dim < 2 or head_dim % 2:
        raise ValueError("head_dim 必须是正偶数")
    if base <= 0:
        raise ValueError("base 必须为正数")
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    indices = torch.arange(0, head_dim, 2, device=q.device, dtype=dtype)
    return base ** (-indices / head_dim)


def _apply_rotations(q, k, angles):
    batch, _, seq_len, head_dim = q.shape
    if k.shape[0] != batch or k.shape[2:] != (seq_len, head_dim):
        raise ValueError("q 和 k 的 batch、序列长度、head_dim 必须相同")
    if angles.shape[:-1] not in ((seq_len,), (1, seq_len), (batch, seq_len)):
        raise ValueError("每个 token 需要一个位置，可以在 batch 内共享")
    cos = angles.cos().unsqueeze(-3)  # 在注意力头之间共享旋转角
    sin = angles.sin().unsqueeze(-3)

    def rotate(x):
        # 第 i 维和第 i + D/2 维组成一个二维旋转平面。
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).to(x.dtype)

    return rotate(q), rotate(k)


def apply_rope(q, k, position_ids=None, base=10000.0):
    """position_ids 为 (T,) 或 (B, T)，默认使用 0 到 T-1。"""
    if position_ids is None:
        position_ids = torch.arange(q.size(-2), device=q.device)
    inv_freq = _inverse_frequencies(q, base)
    angles = position_ids.to(inv_freq)[..., None] * inv_freq
    return _apply_rotations(q, k, angles)


def apply_mrope(q, k, position_ids, sections, base=10000.0):
    """position_ids 为 (3, B, T) 或共享的 (3, T)，依次给出时间、行、列坐标。
    sections 指定每个轴占用多少对旋转维度，三者之和为 D/2。
    """
    inv_freq = _inverse_frequencies(q, base)
    if len(sections) != 3 or min(sections) < 0 or sum(sections) != inv_freq.numel():
        raise ValueError("sections 需要三个非负整数，且总和为 head_dim // 2")
    time, row, col = position_ids.to(inv_freq).unbind(0)
    time_freq, row_freq, col_freq = inv_freq.split(sections)
    angles = torch.cat((time[..., None] * time_freq,
                        row[..., None] * row_freq,
                        col[..., None] * col_freq), dim=-1)
    return _apply_rotations(q, k, angles)


if __name__ == "__main__":
    q = torch.randn(1, 2, 6, 16)
    k = torch.randn_like(q)

    # 一个文本 token、2×2 图像的四个 patch、再接一个文本 token。
    positions = torch.tensor([
        [0, 1, 1, 1, 1, 3],  # 时间
        [0, 1, 1, 2, 2, 3],  # 行
        [0, 1, 2, 1, 2, 3],  # 列
    ])
    q_mm, k_mm = apply_mrope(q, k, positions, sections=(2, 3, 3))

    # 首尾文本 token 的三轴坐标相同，旋转结果与对应位置的一维 RoPE 相同。
    text = [0, 5]
    q_text, k_text = apply_rope(q[:, :, text], k[:, :, text], positions[0, text])
    torch.testing.assert_close(q_mm[:, :, text], q_text)
    torch.testing.assert_close(k_mm[:, :, text], k_text)
