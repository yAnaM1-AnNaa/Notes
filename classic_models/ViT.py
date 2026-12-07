import torch 
import torch.nn as nn

class ViTBlock(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )

    def forward(self, x):
        # x: (batch, tokens, embed_dim)
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        return x + self.mlp(self.norm2(x))


class ViT(nn.Module):
    def __init__(self, image_size=224,patch_size=14,
                in_channels=3,
                num_classes=1000,
                embed_dim=768,
                depth=16,
                num_heads=3,):
        super().__init__()
        self.image_size = image_size
        num_patches = (image_size // patch_size) ** 2
        # Use a convolutional layer to embed the patches
        self.patch_embed = nn.Conv2d(in_channels, 
                                    embed_dim, 
                                    kernel_size=patch_size, 
                                    stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim)) # Learnable position embedding, classic
        # trunc_normal_ initializes the weights of a tensor with values drawn from a 
        # truncated normal distribution. The std parameter specifies the standard deviation of the distribution.
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.Sequential(
            *(ViTBlock(embed_dim, num_heads) for _ in range(depth))
        ) # * unpacks the generator expression into individual arguments for nn.Sequential
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.patch_embed(x)                     # (B, D, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)            # (B, num_patch, D)

        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed

        x = self.blocks(x)                          # 依次调用每个 ViTBlock.forward
        return self.head(self.norm(x[:, 0]))        # 取 CLS，输出 (B, 类别数)