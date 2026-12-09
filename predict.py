from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from segmenter.config import build_base_config
from segmenter.device import resolve_device
from segmenter.model import Segmenter
from segmenter.transforms import get_transforms


config = build_base_config()

# 优先 best.pth，没有就退回最近修改的那个
ckpt_dir = Path("checkpoints")
if (ckpt_dir / "best.pth").exists():
    latest_ckpt = ckpt_dir / "best.pth"
else:
    ckpts = sorted(ckpt_dir.glob("*.pth"), key=lambda p: p.stat().st_mtime)
    if not ckpts:
        raise FileNotFoundError("No checkpoint found in checkpoints/")
    latest_ckpt = ckpts[-1]
print(f"Loading checkpoint: {latest_ckpt}")

model = Segmenter(
    num_classes = config.data.num_classes,
    image_size = config.data.image_size,
    patch_size = config.encoder.patch_size,
    embed_dim = config.encoder.embed_dim,
    encoder_depth = config.encoder.depth,
    encoder_heads = config.encoder.num_heads,
    decoder_depth = config.decoder.decoder_depth,
    decoder_heads = config.decoder.decoder_heads,
    encoder_pretrained = False,  # 下面会覆盖成训练好的权重，不用再下 ImageNet 预训练
)
model.load_state_dict(torch.load(latest_ckpt, map_location="cpu"))
model.eval()

# pick a validation image
val_dir = Path(config.data.root_dir) / "images" / "val"
img_paths = sorted(val_dir.glob("*.jpg"))
if not img_paths:
    raise FileNotFoundError(f"{val_dir} 下没有验证集图片，先跑 `python prepare_data.py`")
img_path = img_paths[0]
print(f"Predicting: {img_path}")

image = Image.open(img_path).convert("RGB")
transform = get_transforms(split = "val", image_size = config.data.image_size)
sample = {"image": image, "mask": None}
sample = transform(sample)
image_tensor = sample["image"].unsqueeze(0)

device = resolve_device(config.train.device)  # cuda > mps > cpu
print(f"Using device: {device}")
model = model.to(device)
image_tensor = image_tensor.to(device)
with torch.no_grad():
    logits = model(image_tensor)
    pred_mask = logits.argmax(dim = 1).squeeze(0).cpu()

pred_mask_np = pred_mask.numpy().astype(np.uint8)

# 预测在 384x384 的压扁空间里，还原回原图尺寸（最近邻，保持类别 id）
orig_w, orig_h = image.size
pred_mask_np = np.array(
    Image.fromarray(pred_mask_np).resize((orig_w, orig_h), Image.NEAREST)
)

# visualize: original image + prediction + overlay
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
ax1.imshow(image)
ax1.set_title("Original Image")
ax1.axis("off")

im = ax2.imshow(pred_mask_np, cmap="tab20", vmin=0, vmax=20)
ax2.set_title("Prediction Mask")
ax2.axis("off")

ax3.imshow(image)
ax3.imshow(pred_mask_np, cmap="tab20", vmin=0, vmax=20, alpha=0.5)
ax3.set_title("Overlay")
ax3.axis("off")

plt.colorbar(im, ax=ax2, ticks=range(0, 21, 5))

output_path = Path("output/prediction.png")
output_path.parent.mkdir(exist_ok=True)
plt.savefig(output_path, bbox_inches="tight")
print(f"Saved to {output_path}")
plt.show()
