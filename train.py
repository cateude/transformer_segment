import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from segmenter.config import build_base_config
from segmenter.model import Segmenter
from segmenter.train_step import train_step
from segmenter.dataset import SegmentionDataset
from segmenter.losses import combined_loss
from segmenter.metrics import pixel_accuracy, dice_score, miou_score
from pathlib import Path

if __name__ == '__main__':
    config = build_base_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(config.train.seed)
    Path("checkpoints").mkdir(exist_ok = True)

    print(f"Using device: {device}")

    train_dataset = SegmentionDataset(root = config.data.root_dir, split = "train")
    val_dataset = SegmentionDataset(root = config.data.root_dir, split = "val")
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size = config.train.batch_size, shuffle = True, num_workers = config.train.num_workers)
    val_loader = DataLoader(val_dataset, batch_size = config.train.batch_size, shuffle = False, num_workers = config.train.num_workers)
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    model = Segmenter(
        num_classes = config.data.num_classes,
        image_size = config.data.image_size,
        patch_size = config.encoder.patch_size,
        embed_dim = config.encoder.embed_dim,
        encoder_depth = config.encoder.depth,
        encoder_heads = config.encoder.num_heads,
        decoder_depth = config.decoder.decoder_depth,
        decoder_heads = config.decoder.decoder_heads,
    ).to(device)
    print("Model loaded.")
    num_classes = config.data.num_classes

    # encoder 用小 lr 微调，decoder（含 logit_scale）用正常 lr，否则预训练 encoder 会被带崩
    encoder_params = list(model.encoder.parameters())
    decoder_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": config.optimizer.encoder_lr},
            {"params": decoder_params, "lr": config.optimizer.lr},
        ],
        weight_decay = config.optimizer.weight_decay
    )
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1e-3, end_factor=1.0,
        total_iters=config.scheduler.warmup_epochs
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.train.epochs - config.scheduler.warmup_epochs,
        eta_min=config.scheduler.min_lr
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[config.scheduler.warmup_epochs]
    )

    scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else torch.amp.GradScaler('cpu')

    criterion = combined_loss

    best_miou = 0

    for epoch in range(config.train.epochs):
        print(f"\n--- Epoch {epoch + 1}/{config.train.epochs} ---")
        sum_loss = 0
        count_loss = 0
        model.train()
        for i, (images, masks) in enumerate(train_loader):
            images, masks = images.to(device), masks.to(device)
            loss = train_step(model, images, masks, optimizer, scaler, criterion)
            sum_loss += loss
            count_loss += 1
            if i % config.train.log_interval == 0:
                print(f"  Batch {i}/{len(train_loader)}, loss={loss:.4f}")

        print(f"  Validating...")
        model.eval()
        val_ious = []
        with torch.no_grad():
            for i, (images, masks) in enumerate(val_loader):
                if i >= 20:
                    break
                images, masks = images.to(device), masks.to(device)
                logits = model(images)
                preds = logits.argmax(dim = 1)
                val_ious.append(miou_score(preds, masks, num_classes))

        mean_iou = sum(val_ious) / len(val_ious)

        scheduler.step()

        print(f"Epoch {epoch + 1}/{config.train.epochs}, Loss: {sum_loss / count_loss:.4f}, Val mIoU: {mean_iou:.4f}")

        torch.save(model.state_dict(), "checkpoints/last.pth")   # 每个 epoch 覆盖存最终权重
        if mean_iou > best_miou:
            best_miou = mean_iou
            torch.save(model.state_dict(), "checkpoints/best.pth")  # 固定名，不再用 epoch 号
            print(f"  ** new best mIoU {best_miou:.4f}, saved best.pth")
       