import random

import numpy as np
import torch
import torchvision.transforms.functional as F
from torchvision.transforms import Compose, InterpolationMode


class Resize:
    def __init__(self, size):
        self.size = size

    def __call__(self, sample):
        image = sample["image"]
        mask = sample["mask"]
        image = F.resize(image, self.size, InterpolationMode.BILINEAR)
        mask = (
            F.resize(mask, self.size, InterpolationMode.NEAREST)
            if mask is not None
            else None
        )
        return {"image": image, "mask": mask}


class ToTensor:
    def __call__(self, sample):
        image = sample["image"]
        mask = sample["mask"]
        image = F.to_tensor(image)
        mask = (
            torch.as_tensor(np.array(mask), dtype=torch.long)
            if mask is not None
            else None
        )
        return {"image": image, "mask": mask}


class Normalize:
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, sample):
        image = sample["image"]
        mask = sample["mask"]
        image = F.normalize(image, mean=self.mean, std=self.std)
        return {"image": image, "mask": mask}


class RandomHorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, sample):
        image = sample["image"]
        mask = sample["mask"]
        if random.random() < self.p:
            image = F.hflip(image)
            if mask is not None:
                mask = F.hflip(mask)
        return {"image": image, "mask": mask}


class RandomCrop:
    def __init__(self, size):
        self.size = size

    def __call__(self, sample):
        image = sample["image"]
        mask = sample["mask"]
        top = random.randint(0, image.size[1] - self.size)
        left = random.randint(0, image.size[0] - self.size)

        image = F.crop(image, top, left, self.size, self.size)
        mask = (
            F.crop(mask, top, left, self.size, self.size) if mask is not None else None
        )
        return {"image": image, "mask": mask}


def get_transforms(split, image_size: int = 512):
    """构造数据增强管道。

    ``image_size`` 必须和 ``config.data.image_size`` 一致，否则 ViT 的 patch_embed
    会报 "Input height (X) doesn't match model (Y)"。
    """
    crop_pad = max(32, image_size // 16)  # 略大于 crop 尺寸，给 RandomCrop 留空间
    if split == "train":
        return Compose(
            [
                Resize((image_size + crop_pad, image_size + crop_pad)),
                RandomHorizontalFlip(p=0.5),
                RandomCrop(size=image_size),
                ToTensor(),
                Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
    return Compose(
        [
            Resize((image_size, image_size)),
            ToTensor(),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

