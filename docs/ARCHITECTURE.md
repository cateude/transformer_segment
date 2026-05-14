# Architecture Notes

## Why This Structure

这个项目采用“模型层、数据层、训练层、脚本层”分离的方式组织文件，核心目标是让 `Transformer Segmenter` 后续便于扩展和替换。

和直接写单文件 demo 相比，这种结构更适合下面两类场景：

- 你要持续做实验，反复改 backbone、decoder、loss
- 你最终希望把项目发展成一个完整训练工程

## Layered Design

### 模型层

模型层对应：

- `segmenter/vit.py`
- `segmenter/decoder.py`
- `segmenter/model.py`

这里的设计原则是：

- `vit.py` 只关心 token 特征提取
- `decoder.py` 只关心如何把 token 变成 mask
- `model.py` 只负责拼装，不承载细节实现

这样拆开后，后面不管是替换 `backbone`，还是新增别的 decoder，影响面都比较小。

### 数据层

数据层对应：

- `segmenter/dataset.py`
- `segmenter/transforms.py`

设计原则是把“读数据”和“改数据”区分开：

- `dataset.py` 负责样本组织
- `transforms.py` 负责样本变换

这样你后续切换增强策略时，不需要改数据集主逻辑。

### 训练层

训练层对应：

- `segmenter/losses.py`
- `segmenter/metrics.py`
- `segmenter/train_step.py`

设计原则是把“优化目标”、“评估方法”和“训练动作”拆开。因为这三者改动频率都很高，而且经常需要单独调试。

### 脚本层

脚本层对应：

- `main.py`
- `train.py`
- `predict.py`

这些文件只负责流程编排，不应该承载太多实现细节。否则项目很快就会变成“能跑，但谁都不敢改”的状态。

## Segmenter-Specific Considerations

`Segmenter` 和传统 `UNet` 风格项目相比，设计重点会更偏向 token 流：

- 输入图像先转 patch
- patch 转 token
- token 在 encoder 中做全局建模
- decoder 根据 token 输出类别 mask

因此文件划分上更强调：

- 编码器独立
- 解码器独立
- token 到 mask 的边界清晰

这也是为什么这里不把所有模型逻辑塞进一个 `segmenter.py` 文件。

## Suggested Future Directories

当项目开始真正训练后，可以继续加：

```text
configs/
checkpoints/
outputs/
tests/
notebooks/
```

建议原则：

- `configs/` 放实验配置
- `checkpoints/` 放模型权重
- `outputs/` 放推理结果和日志
- `tests/` 放模块级测试
- `notebooks/` 放分析和可视化

## Practical Guideline

后续写实现时，尽量遵守这几个边界：

- 不要把训练循环细节塞进 `model.py`
- 不要把数据增强逻辑塞进 `dataset.py`
- 不要把损失和指标写进 `train.py`
- 不要让 `main.py` 变成所有逻辑的大杂烩

这几个边界守住之后，工程会稳定很多。
