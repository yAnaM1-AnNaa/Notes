import math

import torch
import torch.nn as nn


def sincos_embedding(positions, dim):
    # 每个位置由 dim/2 个频率的 cos 和 sin 编码，输出 (N, dim)。
    frequencies = torch.arange(dim // 2, device=positions.device, dtype=torch.float32)
    frequencies = torch.exp(-math.log(10000) * frequencies / (dim // 2))
    angles = positions.float()[:, None] * frequencies
    return torch.cat([angles.cos(), angles.sin()], dim=-1)


def zero_linear(in_dim, out_dim):
    layer = nn.Linear(in_dim, out_dim)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class DiTBlock(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * embed_dim, embed_dim),
        )
        # adaLN-Zero：两个残差分支各有一组平移、缩放和门控，门控初始为零。
        self.modulation = nn.Sequential(nn.SiLU(), zero_linear(embed_dim, 6 * embed_dim))

    def forward(self, x, condition):
        params = self.modulation(condition)[:, None, :]  # (B, 1, 6D)，广播到所有 patch
        attn_shift, attn_scale, attn_gate, mlp_shift, mlp_scale, mlp_gate = params.chunk(6, dim=-1)
        h = self.norm1(x) * (1 + attn_scale) + attn_shift
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_gate * h
        h = self.norm2(x) * (1 + mlp_scale) + mlp_shift
        return x + mlp_gate * self.mlp(h)


class DiT(nn.Module):
    def __init__(self, image_size=32, patch_size=2, in_channels=4, num_classes=1000,
                 embed_dim=384, depth=12, num_heads=6, learn_sigma=False):
        super().__init__()
        if image_size <= 0 or patch_size <= 0 or image_size % patch_size:
            raise ValueError("image_size 和 patch_size 必须为正，且边长必须能被 patch_size 整除")
        if embed_dim <= 0 or embed_dim % 4:
            raise ValueError("二维正弦位置编码要求 embed_dim 为 4 的正整数倍")
        self.image_size = image_size  # 指输入潜变量的边长
        self.patch_size = patch_size
        self.out_channels = 2 * in_channels if learn_sigma else in_channels
        self.patch_embed = nn.Conv2d(in_channels, embed_dim, patch_size, stride=patch_size)

        axis = torch.arange(image_size // patch_size)
        rows, cols = torch.meshgrid(axis, axis, indexing="ij")
        col_embed = sincos_embedding(cols.flatten(), embed_dim // 2)
        row_embed = sincos_embedding(rows.flatten(), embed_dim // 2)
        self.register_buffer("pos_embed", torch.cat([col_embed, row_embed], dim=-1).unsqueeze(0))

        self.time_mlp = nn.Sequential(nn.Linear(256, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim))
        self.class_embed = nn.Embedding(num_classes, embed_dim)
        self.blocks = nn.ModuleList(DiTBlock(embed_dim, num_heads) for _ in range(depth))
        self.norm = nn.LayerNorm(embed_dim, elementwise_affine=False, eps=1e-6)
        self.final_modulation = nn.Sequential(nn.SiLU(), zero_linear(embed_dim, 2 * embed_dim))
        self.head = zero_linear(embed_dim, patch_size ** 2 * self.out_channels)

    def unpatchify(self, patches):
        # 每个 token 预测 P × P 个位置，将它们按原来的行列顺序拼回去。
        batch = patches.size(0)
        p = self.patch_size
        grid = self.image_size // p
        patches = patches.reshape(batch, grid, grid, p, p, self.out_channels)
        return patches.permute(0, 5, 1, 3, 2, 4).reshape(
            batch, self.out_channels, self.image_size, self.image_size
        )

    def forward(self, x, t, y):
        """x 为 (B, C, H, W) 的带噪输入，t 和 y 分别为 (B,) 的时间步和类别索引。"""
        if x.ndim != 4 or x.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError("x 应为 (B, C, image_size, image_size)")
        if t.shape != (x.size(0),) or y.shape != (x.size(0),):
            raise ValueError("每个输入样本需要一个时间步和一个类别索引")
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B, num_patches, D)
        tokens = tokens + self.pos_embed.to(tokens.dtype)
        time_embed = sincos_embedding(t, 256).to(self.time_mlp[0].weight.dtype)
        condition = self.time_mlp(time_embed) + self.class_embed(y)
        for block in self.blocks:
            tokens = block(tokens, condition)

        shift, scale = self.final_modulation(condition)[:, None, :].chunk(2, dim=-1)
        tokens = self.norm(tokens) * (1 + scale) + shift
        return self.unpatchify(self.head(tokens))


if __name__ == "__main__":
    model = DiT(image_size=16, num_classes=10, embed_dim=64, depth=2, num_heads=4)
    x_t = torch.randn(2, 4, 16, 16)
    t = torch.tensor([10, 500])
    y = torch.tensor([2, 7])
    print("Predicted noise shape:", model(x_t, t, y).shape)
