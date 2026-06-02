import torch

def train_step(model, images, masks, optimizer, scaler, criterion) -> float:
    optimizer.zero_grad()
    
    with torch.cuda.amp.autocast():
        logits = model(images)
        loss = criterion(logits, masks)

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    
    return loss.item()