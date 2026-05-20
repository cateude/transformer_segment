import torch
import torch.nn as nn
import torch.nn.functional as F

class DecoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.norm_patch = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim)
        )

    def forward(self, cls_tokens, patch_tokens):
        q = self.norm1(cls_tokens)
        x, _ = self.attn(q, q, q)
        cls_tokens = cls_tokens + x

        q = self.norm2(cls_tokens)
        kv = self.norm_patch(patch_tokens)
        x, _ = self.cross_attn(q, kv, kv)
        cls_tokens = cls_tokens + x

        x = self.mlp(self.norm3(cls_tokens))
        cls_tokens = cls_tokens + x
        return cls_tokens

class MaskTransformer(nn.Module):
    def __init__(self, embed_dim, num_heads, num_classes, depth = 4):
        super().__init__()
        self.embeddings = nn.Parameter(torch.randn(1, num_classes, embed_dim))
        self.decoderblock = nn.ModuleList(
            [DecoderBlock(embed_dim, num_heads) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
    def forward(self, patch_tokens):
        cls = self.embeddings.expand(patch_tokens.shape[0], -1, -1)
        for block in self.decoderblock:
            cls = block(cls, patch_tokens)
        return self.norm(cls)

        

