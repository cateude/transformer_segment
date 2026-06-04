import torch.nn as nn
from .decoder import MaskTransformer
from .vit import VIT
import torch.nn.functional as F

class Segmenter(nn.Module):
    def __init__(self, num_classes = 21, image_size = 384, patch_size = 16):
        super().__init__()
        self.num_classes = num_classes
        self.image_size = image_size
        self.patch_size = patch_size
        num_patches = (image_size // patch_size) ** 2
        self.encoder = VIT(num_patches = num_patches)
        self.decoder = MaskTransformer(embed_dim = 768, num_heads = 12, num_classes = num_classes, depth = 4)

    def forward(self, x):
        B = x.shape[0]
        patch_tokens = self.encoder(x)
        cls_embedding = self.decoder(patch_tokens)
        logits = patch_tokens @ cls_embedding.transpose(1, 2)
        logits = logits.permute(0, 2, 1)

        H_patch = W_patch = x.shape[2] // self.patch_size
        logits = logits.reshape(B, self.num_classes, H_patch, W_patch)

        logits = F.interpolate(logits, size = (self.image_size, self.image_size), mode = 'bilinear', align_corners = False)

        return logits

