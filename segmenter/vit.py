import os

# 国内走 HF 镜像：必须在 import timm（会拉起 huggingface_hub）之前设置
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import timm  # noqa: E402  镜像必须在 timm 导入前生效
import torch.nn as nn  # noqa: E402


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

        name = _TIMM_NAME[embed_dim]
        common = dict(num_classes=0, img_size=image_size)  # 去掉分类头，尺寸与 config 对齐（必要时插值 pos_embed）
        try:
            self.backbone = timm.create_model(name, pretrained=pretrained, **common)
        except Exception as exc:  # 镜像/网络不可用时退化到随机初始化，不要直接崩掉整个训练
            if not pretrained:
                raise
            print(f"[VIT] 预训练权重下载失败（{type(exc).__name__}）")
            print(f"[VIT] HF_ENDPOINT = {os.environ.get('HF_ENDPOINT')}")
            print(f"[VIT] 退回随机初始化：{name}；想用预训练请先手动下载权重，")
            print("[VIT] 或在 config 里设 encoder.pretrained = False")
            self.backbone = timm.create_model(name, pretrained=False, **common)
            self.pretrained_loaded = False
        else:
            self.pretrained_loaded = True

        # 切掉 cls / register 等前缀 token 的数量
        self.num_prefix_tokens = self.backbone.num_prefix_tokens

    def forward(self, x):
        tokens = self.backbone.forward_features(x)   # (B, num_prefix + num_patches, embed_dim)
        return tokens[:, self.num_prefix_tokens:, :]  # 只保留 patch token
