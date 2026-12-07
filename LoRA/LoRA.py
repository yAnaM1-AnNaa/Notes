import torch
import torch.nn as nn

class LoRA(nn.Module):
    # base is the original linear layer
    def __init__(self, base, rank=4, alpha=4):
        super().__init__()
        self.base = base.requires_grad_(False)  # Freeze the base model
        self.scale = alpha / rank

        self.lora_A = nn.Linear(base.in_features, rank, bias=False).to(base.weight)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False).to(base.weight)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        update = self.lora_B(self.lora_A(x))
        return self.base(x) + self.scale * update