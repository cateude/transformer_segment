# Transformer Segmenter

这是一个基于 `Transformer` 架构实现 `Segmenter` 语义分割模型的工程骨架。

当前仓库只搭建目录结构、模块边界和职责划分，不包含具体模型实现代码。这样做的目的，是先把工程层次和后续扩展点定清楚，再逐步补编码器、解码器、训练流程和数据处理，避免一开始把所有逻辑堆进单文件里。

## 项目目标

这个项目的目标不是先写一个能跑通的临时脚本，而是先搭一个适合后续迭代的分割工程。围绕 `Segmenter`，后续通常会不断增加以下内容：

- 不同大小的 `ViT` 编码器
- 不同类别数的数据集适配
- 训练、验证、推理三条流程
- 指标统计、日志记录、权重保存
- 数据增强、断点恢复、配置管理

如果一开始不把结构拆开，后面补功能时会很容易出现模块耦合、文件职责混乱、训练脚本越来越难维护的问题。

## 当前目录结构

```text
transformer_segment/
├─ segmenter/
│  ├─ __init__.py
│  ├─ config.py
│  ├─ dataset.py
│  ├─ decoder.py
│  ├─ losses.py
│  ├─ metrics.py
│  ├─ model.py
│  ├─ train_step.py
│  ├─ transforms.py
│  └─ vit.py
├─ main.py
├─ train.py
├─ predict.py
├─ pyproject.toml
└─ README.md
```

## 文件职责

### `segmenter/` 包

- `config.py`
  统一放模型参数、训练参数、数据参数和路径参数。后续如果要接 `yaml`、`json` 或 dataclass 配置，这里会是入口。

- `vit.py`
  放 `Vision Transformer` 编码器相关内容。这里负责图像切 patch、位置编码、Transformer blocks，以及输出给分割头的 token 特征。

- `decoder.py`
  放分割解码器。对于 `Segmenter`，这里通常对应 `mask transformer decoder` 或其它把 patch token 转成 segmentation map 的模块。

- `model.py`
  放总模型装配逻辑。职责是把 `encoder` 和 `decoder` 接起来，对外暴露统一的 `forward` 接口。

- `dataset.py`
  放数据集定义。负责图片和 mask 的读取、标签格式整理、训练集验证集切分等。

- `transforms.py`
  放图像和标签的预处理与增强逻辑，例如 resize、normalize、flip、crop。单独拆开是为了避免数据集类变得又长又难复用。

- `losses.py`
  放损失函数定义，例如 `CrossEntropyLoss`、`Dice Loss` 或组合损失。

- `metrics.py`
  放评估指标，例如 `mIoU`、`Dice`、`Pixel Accuracy`。训练损失和评估指标拆分，可以避免训练逻辑和验证逻辑混在一起。

- `train_step.py`
  放单步训练逻辑，例如前向、反向、优化器更新、loss 返回。它的粒度故意比 `train.py` 更小，方便你以后做混合精度、梯度累积或多卡训练。

- `__init__.py`
  用来暴露包级入口。后续如果你希望外部直接 `from segmenter import Segmenter`，这里就是统一出口。

### 顶层脚本

- `main.py`
  预留项目统一入口。你后续可以把它做成命令分发入口，例如根据参数选择 `train`、`predict`、`eval`。

- `train.py`
  负责完整训练流程。包括读取配置、构建数据集、构建模型、训练循环、验证、保存权重。

- `predict.py`
  负责推理流程。包括加载权重、处理单张图片或批量图片、输出预测 mask、保存可视化结果。

## 设计思路

### 1. 先按职责拆，再写实现

这个仓库现在刻意只保留骨架，是因为 `Segmenter` 这类模型虽然核心结构不算特别多，但一旦把训练、推理、数据处理一起写进去，代码会很快失控。

先拆职责有几个直接好处：

- 模型结构改动不会影响训练脚本框架
- 更换数据集时不需要改模型代码
- 增加损失函数和指标时不会污染主模型文件
- 后续调试某一层时，定位范围更小

### 2. 编码器和解码器必须分离

`Segmenter` 的核心可以理解成两段：

1. 编码器把图像转换成 patch/token 特征
2. 解码器把 token 特征还原成像素级分类结果

把两者拆开有两个原因：

- 方便后续替换不同的 `ViT backbone`
- 方便对比不同 decoder 设计，而不必重写整个模型

这对实验很重要。你后面很可能会比较：

- `ViT-Tiny / Small / Base`
- 是否使用预训练编码器
- 不同 decoder 深度
- 不同 mask 生成方式

如果不拆开，实验成本会很高。

### 3. 训练流程和单步逻辑分离

很多初版项目喜欢把所有训练代码直接塞进 `train.py`。短期看很快，长期看很难维护。

这里单独留了 `train_step.py`，是因为后续你很可能需要逐步加这些能力：

- 混合精度训练
- 梯度裁剪
- 梯度累积
- 多损失加权
- 学习率调度

如果单步逻辑单独拆出来，这些改动会更容易控制。

### 4. 数据处理单独成层

图像分割项目里，一个常见问题是：

- 数据集类里写了读取逻辑
- 同时又写了 resize
- 同时又写了 augmentation
- 最后还夹杂标签映射

这样会让 `dataset.py` 变成一个过大的“杂糅文件”。

所以这里单独预留 `transforms.py`，让数据读取和数据变换保持分层。后续如果要切换 `albumentations` 或 `torchvision` 风格，也更容易调整。

### 5. 为实验迭代预留扩展口

一个分割项目最终不只是“有模型”就够了，还要能支持实验管理。这个骨架的目的就是为下面这些扩展提前留接口：

- 新增 `configs/` 目录管理多组实验参数
- 新增 `checkpoints/` 保存权重
- 新增 `outputs/` 保存预测图和日志
- 新增 `notebooks/` 做可视化分析
- 新增 `tests/` 做模块测试

也就是说，这个结构不是为了“最少文件数”，而是为了“后续扩展时不推倒重来”。

## 推荐的后续扩展顺序

如果你下一步继续做，我建议按这个顺序补：

1. 先补 `config.py`，把模型参数和训练参数定义清楚
2. 再补 `model.py`、`vit.py`、`decoder.py` 的接口约定
3. 再补 `dataset.py` 和 `transforms.py`
4. 然后补 `losses.py`、`metrics.py`
5. 最后再补 `train.py` 和 `predict.py`

原因很简单：先把输入输出接口定清楚，后面的训练和推理流程才不会反复返工。

## 文档补充

如果你想看更偏架构说明的版本，可以继续看：

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
