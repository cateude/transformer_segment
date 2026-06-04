import torch

def pixel_accuracy(predictions, targets, ignore_index = 255):
    current = (predictions == targets).float()
    mask = (targets != ignore_index)
    current = current * mask
    return current.sum() / mask.sum()

def miou_score(predictions, targets, num_classes, ignore_index = 255):
    ious = []
    for c in range(num_classes):
        pred_c = predictions == c
        true_c = targets == c
        intersection = (pred_c * true_c).sum()
        union = (pred_c | true_c).sum()
        if union == 0:
            continue
        iou = intersection / union
        ious.append(iou)
    return sum(ious) / len(ious)

def dice_score(predictions, targets, num_classes, ignore_index = 255):
    dices = []
    for c in range(num_classes):
        pred_c = predictions == c
        true_c = targets == c
        intersection = (pred_c * true_c).sum()
        if pred_c.sum() + true_c.sum() == 0:
            continue
        dice = (2 * intersection) / (pred_c.sum() + true_c.sum())
        dices.append(dice)
    return sum(dices) / len(dices)
