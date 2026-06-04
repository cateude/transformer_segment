import torch
import torch.nn as nn

class PatchEmbed(nn.Module):
    def __init__(self, embed_dim: int, patch_size: int, num_patches: int):
        super().__init__()
        self.proj = nn.Conv2d(in_channels = 3, out_channels = embed_dim, kernel_size = patch_size, stride = patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)
        x = x + self.pos_embed
        return x

class Block(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first = True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.mlp(self.norm2(x))
        return x

class VIT(nn.Module):
    def __init__(self, num_patches: int = 576):
        super().__init__()
        self.patchEmbed = PatchEmbed(embed_dim = 768, patch_size = 16, num_patches = num_patches)
        self.blocks = nn.ModuleList([Block(embed_dim = 768, num_heads = 12) for _ in range(12)])
        self.norm = nn.LayerNorm(768)

    def forward(self, x):
        x = self.patchEmbed(x)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return x