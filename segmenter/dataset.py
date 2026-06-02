from torch.utils.data import Dataset
from segmenter.transforms import get_transforms
from pathlib import Path
from PIL import Image

class SegmentionDataset(Dataset):
    def __init__(self, root, split):
        super().__init__()
        self.split = split
        self.transform = get_transforms(split)
        img_dir = Path(root) / "images" / split 
        self.image_paths = sorted(img_dir.glob("*.jpg"))
        self.mask_paths = sorted((Path(root) / "masks" / split).glob("*.png"))

    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        mask = Image.open(self.mask_paths[idx])
        sample = {"image": image, "mask": mask}
        sample = self.transform(sample)

        return sample["image"], sample["mask"]