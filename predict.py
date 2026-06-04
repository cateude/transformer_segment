import matplotlib.pyplot  as plt
import numpy as np
import torch
from segmenter.model import Segmenter
from segmenter.config import build_base_config
from segmenter.transforms import get_transforms
from PIL import Image
from pathlib import Path

config = build_base_config()
model = Segmenter(num_classes = config.data.num_classes)
model.load_state_dict(torch.load("checkpoints/segmenter_baseline_epoch_99.pth"))
model.eval()

image = Image.open("path/to/image.jpg").convert("RGB")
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
Path("output").mkdir(exist_ok = True)
plt.imshow(pred_mask_np, cmap = "tab20")
plt.colorbar()
plt.savefig("output/prediction.png")
plt.show()

