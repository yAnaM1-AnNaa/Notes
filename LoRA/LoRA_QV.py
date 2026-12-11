import torch
import torch.nn as nn
from torch.nn.utils import parametrize

from classic_models.ViT import ViTBlock


class QVLoRA(nn.Module):
    def __init__(self, dim, rank=4, alpha=4):
        super().__init__()
        self.scale = alpha / rank

        self.loraA_q = nn.Parameter(torch.randn(dim, rank) * 0.02)
        self.loraB_q = nn.Parameter(torch.zeros(rank, dim))
        self.loraA_v = nn.Parameter(torch.randn(dim, rank) * 0.02)
        self.loraB_v = nn.Parameter(torch.zeros(rank, dim))

    def forward(self, weight):
        Wq, Wk, Wv = weight.chunk(3, dim=0)
        delta_q = self.loraA_q @ self.loraB_q
        delta_v = self.loraA_v @ self.loraB_v

        # PyTorch 用 x @ W.T 做投影，因此把 (A @ B).T 加到 W 上。
        Wq = Wq + self.scale * delta_q.T
        Wv = Wv + self.scale * delta_v.T
        return torch.cat([Wq, Wk, Wv], dim=0)


def apply_lora(model_path:str):
    block = ViTBlock(embed_dim=768, num_heads=3)
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    block.load_state_dict(state)

    block.requires_grad_(False)
    adapter = QVLoRA(block.attn.embed_dim)
    # attention 读取 in_proj_weight 时，PyTorch 会把原权重传给 adapter。
    parametrize.register_parametrization(block.attn, "in_proj_weight", adapter)
    return block


if __name__ == "__main__":
    block = apply_lora('model_path')  # 传入单个 ViTBlock 的 state_dict 路径。
    x = torch.randn(1, 5, block.attn.embed_dim)
    print("Block output shape:", block(x).shape)
    print("Trainable parameters:")
    for name, parameter in block.named_parameters():
        if parameter.requires_grad:
            print(name, tuple(parameter.shape))
