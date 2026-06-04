import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from segmenter.config import build_base_config
from segmenter.model import Segmenter
from segmenter.train_step import train_step
from segmenter.dataset import SegmentionDataset
from segmenter.losses import cross_entropy_loss, dice_loss, focal_loss
from segmenter.metrics import pixel_accuracy, dice_score, miou_score
from pathlib import Path

config = build_base_config()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(config.train.seed)
Path("checkpoints").mkdir(exist_ok = True)

train_dataset = SegmentionDataset(root = config.data.root_dir, split = "train")
val_dataset = SegmentionDataset(root = config.data.root_dir, split = "val")
train_loader = DataLoader(train_dataset, batch_size = config.train.batch_size, shuffle = True, num_workers = config.train.num_workers)
val_loader = DataLoader(val_dataset, batch_size = config.train.batch_size, shuffle = False, num_workers = config.train.num_workers)

model = Segmenter(num_classes = config.data.num_classes).to(device)
num_classes = config.data.num_classes

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr = config.optimizer.lr,
    weight_decay = config.optimizer.weight_decay
)
cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = config.train.epochs, eta_min = config.scheduler.min_lr)

scaler = torch.cuda.amp.GradScaler()

criterion = cross_entropy_loss

best_miou = 0

for epoch in range(config.train.epochs):
    sum_loss = 0
    count_loss = 0
    model.train()
    for images, masks in train_loader:
        images, masks = images.to(device), masks.to(device)
        loss = train_step(model, images, masks, optimizer, scaler, criterion)
        sum_loss += loss
        count_loss += 1

    model.eval()
    val_ious = []
    with torch.no_grad():
        for images, masks in val_loader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            preds = logits.argmax(dim = 1)
            val_ious.append(miou_score(preds, masks, num_classes))

    mean_iou = sum(val_ious) / len(val_ious)

    cosine_scheduler.step()

    print(f"Epoch {epoch + 1}/{config.train.epochs}, Loss: {sum_loss / count_loss:.4f}, Val mIoU: {mean_iou:.4f}")

    if mean_iou > best_miou:
        best_miou = mean_iou
        torch.save(model.state_dict(), f"checkpoints/model_epoch_{epoch}.pth")
       