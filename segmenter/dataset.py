from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from segmenter.transforms import get_transforms


class SegmentionDataset(Dataset):
    def __init__(self, root, split, image_size: int = 512):
        super().__init__()
        self.split = split
        self.transform = get_transforms(split, image_size=image_size)
        img_dir = Path(root) / "images" / split
        self.image_paths = sorted(img_dir.glob("*.jpg"))
        self.mask_paths = sorted((Path(root) / "masks" / split).glob("*.png"))

        print(f"  Loading {split} images into memory...")
        self.images = [Image.open(p).convert("RGB") for p in self.image_paths]
        self.masks = [Image.open(p) for p in self.mask_paths]
        print(f"  {split} split loaded ({len(self.images)} samples).")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        sample = {"image": self.images[idx], "mask": self.masks[idx]}
        sample = self.transform(sample)
        return sample["image"], sample["mask"]