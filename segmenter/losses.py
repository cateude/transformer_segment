import torch
import torch.nn.functional as F

def cross_entropy_loss(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = 255) -> torch.Tensor:
    return F.cross_entropy(logits, targets, ignore_index = ignore_index)

def dice_loss(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = 255, eps: float = 1e-6) -> torch.Tensor:
    probs = F.softmax(logits, dim = 1)
    num_classes = logits.shape[1]
    mask = targets != ignore_index
    one_hot = F.one_hot(
        targets.clamp(0), num_classes
    ).permute(0, 3, 1, 2).float()

    inter = (probs * one_hot * mask[:, None]).sum(dim = (0, 2, 3))
    union = (probs * mask[:, None]).sum(dim = (0, 2, 3)) + (one_hot * mask[:, None]).sum(dim = (0, 2, 3))
    dice = (2 * inter + eps) / (union + eps)
    return 1 - dice.mean()

def focal_loss(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = 255, gamma: float = 2.0) -> torch.Tensor:
    ce = F.cross_entropy(logits, targets, ignore_index = ignore_index, reduction = 'none')
    p_t = torch.exp(-ce)
    loss = (1 - p_t) ** gamma * ce
    mask = targets != ignore_index
    return loss[mask].mean()
    