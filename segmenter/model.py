import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoder import MaskTransformer
from .vit import VIT


class Segmenter(nn.Module):
    def __init__(
        self,
        num_classes=21,
        image_size=384,
        patch_size=16,
        embed_dim=768,
        encoder_depth=12,
        encoder_heads=12,
        decoder_depth=4,
        decoder_heads=12,
        encoder_pretrained=True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.image_size = image_size
        self.patch_size = patch_size
        num_patches = (image_size // patch_size) ** 2
        self.encoder = VIT(
            num_patches=num_patches,
            embed_dim=embed_dim,
            depth=encoder_depth,
            num_heads=encoder_heads,
            patch_size=patch_size,
            pretrained=encoder_pretrained,
        )
        self.decoder = MaskTransformer(
            embed_dim=embed_dim,
            num_heads=decoder_heads,
            num_classes=num_classes,
            depth=decoder_depth,
        )
        # 可学习温度：L2 归一化后点积落在 [-1,1]，需放大才能让 softmax 有区分度（CLIP 同款，init 1/0.07）
        self.logit_scale = nn.Parameter(torch.log(torch.tensor(1.0 / 0.07)))

    def forward(self, x):
        B = x.shape[0]
        patch_tokens = self.encoder(x)
        cls_embedding = self.decoder(patch_tokens)

        patch_tokens = F.normalize(patch_tokens, dim=-1)
        cls_embedding = F.normalize(cls_embedding, dim=-1)
        logit_scale = self.logit_scale.exp().clamp(max=100.0)
        logits = logit_scale * (patch_tokens @ cls_embedding.transpose(1, 2))
        logits = logits.permute(0, 2, 1)

        H_patch = W_patch = x.shape[2] // self.patch_size
        logits = logits.reshape(B, self.num_classes, H_patch, W_patch)

        logits = F.interpolate(
            logits,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )

        return logits
