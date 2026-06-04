# CLAUDE.md — transformer_segment

## 项目目标
基于 Segmenter 论文实现 Transformer 语义分割模型，用于 Pascal VOC 风格数据集（21类，ignore_index=255）。

## 架构
```
Image (512x512)
  → patch embed (16x16 patches → 1024 tokens)
  → ViT-Base encoder (embed_dim=768, depth=12, heads=12)
  → Mask Transformer decoder (dim=768, depth=2, heads=12)
  → segmentation mask (H×W×21)
```

## 文件结构
| 文件 | 状态 | 说明 |
|------|------|------|
| `segmenter/config.py` | ✅ 完成 | 所有超参数，dataclass 结构，`build_base_config()` 返回实例 |
| `segmenter/losses.py` | ✅ 完成 | CrossEntropy + Dice + Focal loss |
| `segmenter/vit.py` | ✅ 完成 | ViT-Base encoder（PatchEmbed + Block × 12 + LayerNorm） |
| `segmenter/decoder.py` | ✅ 完成 | Mask Transformer decoder（DecoderBlock × 4，self-attn + cross-attn + MLP） |
| `segmenter/model.py` | ✅ 完成 | 组装 encoder + decoder，输出 (B, 21, 512, 512) logits |
| `segmenter/dataset.py` | ✅ 完成 | 图像/mask 数据加载，接收 root+split，返回 (image_tensor, mask_tensor) |
| `segmenter/transforms.py` | ✅ 完成 | Resize/ToTensor/Normalize/RandomHorizontalFlip/RandomCrop + get_transforms |
| `segmenter/metrics.py` | ✅ 完成 | mIoU、Dice、pixel accuracy（均忽略 ignore_index=255，跳过空类别） |
| `segmenter/train_step.py` | ✅ 完成 | 单步 forward/backward（AMP，返回 loss.item()） |
| `train.py` | ✅ 完成 | 完整训练循环：DataLoader、优化器、scheduler、epoch 循环、checkpoint 保存 |
| `predict.py` | ✅ 完成 | 加载 checkpoint → 单张图像推理 → 保存预测可视化到 `output/prediction.png` |
| `prepare_data.py` | ✅ 完成 | 下载并解压 VOC2012，整理为 `data/images` + `data/masks` 目录结构 |

## 训练配置（config.py）
- 优化器：AdamW，lr=1e-4，weight_decay=0.01
- 调度器：cosine decay，warmup=5 epochs，min_lr=1e-6
- batch_size=8，epochs=100，AMP 开启，seed=42
- 检查点保存至 `checkpoints/`

## 数据目录
```
data/
  images/{train,val}/   # RGB 图像
  masks/{train,val}/    # 语义标签（0-20 类，255=忽略）
```

## 推荐实现顺序
1. `segmenter/vit.py` — patch embed + transformer encoder
2. `segmenter/decoder.py` — mask transformer decoder
3. `segmenter/model.py` — 组装完整模型
4. `segmenter/dataset.py` + `transforms.py` — 数据管道
5. `segmenter/metrics.py` — 评估指标
6. `segmenter/train_step.py` — 训练步骤
7. `train.py` / `predict.py` — 入口脚本

## 环境
- Python >= 3.12，PyTorch >= 2.12

## 已确认的 bug
- ~~`vit.py:22` `Block` 里 `nn.MultiheadAttention` 缺少 `batch_first=True`~~  ✅ 已修复
- ~~`train.py:4` `from segmenter.config import config` 应改为 `from segmenter.config import build_base_config`~~  ✅ 已修复

## 关键概念备忘
- **glob**：按模式匹配文件路径，`*.jpg` 匹配所有 jpg 文件，类似简化版正则
- **split 参数**：字符串 `"train"` 或 `"val"`，用于选择数据子目录和对应 transform，数据划分在准备阶段已完成
- **transforms 设计**：每个 transform 接收 `{"image": ..., "mask": ...}` 字典，图像和 mask 同步处理，Normalize 只作用于 image
- **config 结构**：`SegmenterConfig` 是顶层 dataclass，子字段 `data / encoder / decoder / optimizer / scheduler / train`，用 `build_base_config()` 创建并验证实例
- **train_step 签名**：`train_step(model, images, masks, optimizer, scaler, criterion) -> float`

## 下一步
所有模块已实现完成，项目可以开始训练。运行顺序：
1. `python prepare_data.py` — 准备数据集（已完成）
2. `python train.py` — 开始训练
3. `python predict.py` — 推理单张图像

## 协作模式
- 代码由用户自己编写，Claude 负责解答疑惑
- Claude 的角色：解释概念、指出思路、review 代码、定位 bug，不主动替用户写实现
- 用户提问时，优先给出简洁的原理说明 + 关键提示，而非直接给出完整代码
