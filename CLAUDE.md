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
| `config.py` | ✅ 完成 | 所有超参数（模型/训练/数据） |
| `segmenter/losses.py` | ✅ 完成 | CrossEntropy + Dice + Focal loss |
| `segmenter/vit.py` | ✅ 完成 | ViT-Base encoder（patch embed + transformer blocks） |
| `segmenter/decoder.py` | ✅ 完成 | Mask Transformer decoder |
| `segmenter/model.py` | ✅ 完成 | 组装 encoder + decoder |
| `segmenter/dataset.py` | 🔲 TODO | 图像/mask 数据加载 |
| `segmenter/transforms.py` | ✅ 完成 | Resize/ToTensor/Normalize/RandomHorizontalFlip/RandomCrop + get_transforms |
| `segmenter/metrics.py` | 🔲 TODO | mIoU、Dice、pixel accuracy |
| `segmenter/train_step.py` | 🔲 TODO | 单步 forward/backward |
| `train.py` | 🔲 TODO | 完整训练循环 |
| `predict.py` | 🔲 TODO | 推理脚本 |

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
- `vit.py:22` `Block` 里 `nn.MultiheadAttention` 缺少 `batch_first=True`，需要修复

## 今天讨论的关键概念（2026-05-27）
- **embed_dim**：每个 patch 的向量维度（768），不是 patch 数量
- **num_patches**：patch 总数（1024），和 embed_dim 是两个独立概念
- **LayerNorm**：对单个 token 的 768 个数字归一化，防止数值爆炸，加在 attention/MLP 之前
- **MultiheadAttention**：把 768 维拆成 12 个 64 维 head，每个 head 独立学一种关系
- **self-attention vs cross-attention**：自己查自己传 `(q,q,q)`，A 查 B 传 `(q,kv,kv)`
- **残差连接**：`x = x + attn(x)`，防止梯度消失，让网络至少不比原来差
- **logits**：未经 softmax 的原始得分，CrossEntropy loss 内部已包含 softmax
- **argmax**：取最大得分的类别索引，推理时用

## 下一步
写 `dataset.py`：继承 `torch.utils.data.Dataset`，实现 `__init__`、`__len__`、`__getitem__`，调用 `get_transforms(split)`。
数据暂时没有，先把代码结构写好，之后放几张图进去测试。

## 协作模式
- 代码由用户自己编写，Claude 负责解答疑惑
- Claude 的角色：解释概念、指出思路、review 代码、定位 bug，不主动替用户写实现
- 用户提问时，优先给出简洁的原理说明 + 关键提示，而非直接给出完整代码
