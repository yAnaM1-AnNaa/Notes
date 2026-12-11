"""GPT-3 的 decoder-only Transformer 架构笔记。

默认用小尺寸展示数据流。论文的 175B 版本有 96 层、96 个注意力头，
隐藏维度 D=12288，每头 128 维，上下文长度为 2048。
完整因果注意力与局部因果注意力逐层交替，下面用布尔 mask 表示可见范围。
参考 Brown et al. (2020), §2.1 / Table 2.1: https://arxiv.org/abs/2005.14165
"""

import torch
import torch.nn as nn


class GPT3Block(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * embed_dim, embed_dim),
        )

    def forward(self, x, attn_mask):
        # 与 ViTBlock 一样先做 LayerNorm；GPT 的 mask 限制了每个位置能看到哪些 token。
        h = self.norm1(x)
        h, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + h
        return x + self.mlp(self.norm2(x))               # (B, T, D)


class GPT3(nn.Module):
    def __init__(self, vocab_size=50257, max_seq_len=128, embed_dim=128,
                 depth=4, num_heads=4, local_window=32):
        super().__init__()
        if local_window < 1:
            raise ValueError("local_window 至少为 1，当前位置需要看到自己")
        self.max_seq_len = max_seq_len
        self.local_window = local_window                 # 教学示例的窗口宽度，含当前位置
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Embedding(max_seq_len, embed_dim)  # 可学习的绝对位置编码
        self.blocks = nn.ModuleList(GPT3Block(embed_dim, num_heads) for _ in range(depth))
        self.norm = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        self.lm_head.weight = self.token_embed.weight    # 输入词嵌入与输出词表投影共享权重

    def forward(self, input_ids):
        """input_ids: (B, T) 的整数 token ID。返回 (B, T, V) 的原始词表分数。"""
        seq_len = input_ids.size(1)
        if seq_len > self.max_seq_len:
            raise ValueError("输入长度超过位置编码表的大小")
        positions = torch.arange(seq_len, device=input_ids.device)
        x = self.token_embed(input_ids) + self.pos_embed(positions)  # (B, T, D)

        # 第 i 行、第 j 列对应「位置 i 能否读位置 j」。MultiheadAttention 中 True 表示屏蔽。
        distance = positions[:, None] - positions[None, :]          # distance[i, j] = i - j
        causal_mask = distance < 0                                  # 屏蔽未来位置 j > i
        local_mask = causal_mask | (distance >= self.local_window)  # 额外屏蔽太远的历史
        for i, block in enumerate(self.blocks):
            x = block(x, causal_mask if i % 2 == 0 else local_mask)

        # 每个位置都要预测下一个 token，因此保留 T 维；logits[b, t] 有 V 个候选分数。
        return self.lm_head(self.norm(x))                           # (B, T, V)
