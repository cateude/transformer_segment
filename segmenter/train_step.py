import torch


def train_step(model, images, masks, optimizer, scaler, criterion) -> float:
    optimizer.zero_grad(set_to_none=True)
    device_type = images.device.type

    # autocast 只在 CUDA 上启用；MPS 上部分算子/bfloat16 组合仍有风险，保持 fp32
    with torch.amp.autocast(device_type, enabled=device_type == "cuda"):
        logits = model(images)
        loss = criterion(logits, masks)

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

    return loss.item()
