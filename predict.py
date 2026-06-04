import matplotlib.pyplot as plt
import numpy as np
import torch
from segmenter.model import Segmenter
from segmenter.config import build_base_config
from segmenter.transforms import get_transforms
from PIL import Image
from pathlib import Path

config = build_base_config()

# find latest checkpoint
ckpt_dir = Path("checkpoints")
ckpts = sorted(ckpt_dir.glob("*.pth"), key=lambda p: int(p.stem.split("_")[-1]))
if not ckpts:
    raise FileNotFoundError("No checkpoint found in checkpoints/")
latest_ckpt = ckpts[-1]
print(f"Loading checkpoint: {latest_ckpt}")

model = Segmenter(
    num_classes = config.data.num_classes,
    image_size = config.data.image_size,
    patch_size = config.encoder.patch_size,
)
model.load_state_dict(torch.load(latest_ckpt, map_location="cpu"))
model.eval()

# pick a validation image
val_dir = Path(config.data.root_dir) / "images" / "val"
img_paths = sorted(val_dir.glob("*.jpg"))
img_path = img_paths[0]
print(f"Predicting: {img_path}")

image = Image.open(img_path).convert("RGB")
transform = get_transforms(split = "val")
sample = {"image": image, "mask": None}
sample = transform(sample)
image_tensor = sample["image"].unsqueeze(0)

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
model = model.to(device)
image_tensor = image_tensor.to(device)
with torch.no_grad():
    logits = model(image_tensor)
    pred_mask = logits.argmax(dim = 1).squeeze(0).cpu()

pred_mask_np = pred_mask.numpy()

# visualize: original image + prediction side by side
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
ax1.imshow(image)
ax1.set_title("Original Image")
ax1.axis("off")

im = ax2.imshow(pred_mask_np, cmap="tab20", vmin=0, vmax=20)
ax2.set_title("Prediction Mask")
ax2.axis("off")

plt.colorbar(im, ax=ax2, ticks=range(0, 21, 5))

plt.show()
