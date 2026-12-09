import torch
import torch.nn.functional as F


def cross_entropy_loss(
    logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = 255
) -> torch.Tensor:
    return F.cross_entropy(logits, targets, ignore_index=ignore_index)


def dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = 255,
    eps: float = 1e-6,
) -> torch.Tensor:
    probs = F.softmax(logits, dim=1)
    num_classes = logits.shape[1]
    mask = targets != ignore_index
    one_hot = (
        F.one_hot(
            targets.clamp(0, num_classes - 1),
            num_classes,  # 夹住上界，避免 ignore_index=255 让 one_hot 越界；这些位置后面被 mask 乘掉
        )
        .permute(0, 3, 1, 2)
        .float()
    )

    inter = (probs * one_hot * mask[:, None]).sum(dim=(0, 2, 3))
    target_per_class = (one_hot * mask[:, None]).sum(dim=(0, 2, 3))
    union = (probs * mask[:, None]).sum(dim=(0, 2, 3)) + target_per_class
    dice = (2 * inter + eps) / (union + eps)
    present = target_per_class > 0  # 只统计当前 batch 真实出现的类别，缺失类不拉低均值
    return 1 - dice[present].mean()


def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = 255,
    gamma: float = 2.0,
) -> torch.Tensor:
    ce = F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction="none")
    p_t = torch.exp(-ce)
    loss = (1 - p_t) ** gamma * ce
    mask = targets != ignore_index
    return loss[mask].mean()


def combined_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = 255,
    focal_weight: float = 1.0,
    dice_weight: float = 1.0,
) -> torch.Tensor:
    # focal 盯像素级分类，dice 盯区域重叠、对类别不平衡更鲁棒，两者互补
    focal = focal_loss(logits, targets, ignore_index=ignore_index)
    dice = dice_loss(logits, targets, ignore_index=ignore_index)
    return focal_weight * focal + dice_weight * dice
