import os
# 国内走 HF 镜像，必须在 import timm（huggingface_hub）之前设置
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch.nn as nn
import timm

# embed_dim -> timm 预训练模型名（patch16 / 384 输入）
_TIMM_NAME = {
    384: "vit_small_patch16_384",
    768: "vit_base_patch16_384",
}

class VIT(nn.Module):
    """用 timm 的 ImageNet 预训练 ViT 当 encoder。

    forward_features 输出含前缀 token（cls 等），这里切掉，只返回 patch token，
    形状 (B, num_patches, embed_dim)，直接喂给 MaskTransformer decoder。
    """
    def __init__(self, num_patches: int = 576, embed_dim: int = 384, depth: int = 8,
                 num_heads: int = 6, patch_size: int = 16, pretrained: bool = True):
        super().__init__()
        if embed_dim not in _TIMM_NAME:
            raise ValueError(f"没有对应 embed_dim={embed_dim} 的 timm 模型，支持 {list(_TIMM_NAME)}")
        image_size = int(num_patches ** 0.5) * patch_size

        self.backbone = timm.create_model(
            _TIMM_NAME[embed_dim],
            pretrained=pretrained,
            num_classes=0,        # 去掉分类头
            img_size=image_size,  # 与 config 的 image_size 对齐（必要时插值 pos_embed）
        )
        # 切掉 cls / register 等前缀 token 的数量
        self.num_prefix_tokens = self.backbone.num_prefix_tokens

    def forward(self, x):
        tokens = self.backbone.forward_features(x)   # (B, num_prefix + num_patches, embed_dim)
        return tokens[:, self.num_prefix_tokens:, :]  # 只保留 patch token
