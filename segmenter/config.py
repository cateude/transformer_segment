from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(slots=True)
class DataConfig:
    root_dir: Path = Path("data")
    train_image_dir: str = "images/train"
    train_mask_dir: str = "masks/train"
    val_image_dir: str = "images/val"
    val_mask_dir: str = "masks/val"
    image_size: int = 512
    in_channels: int = 3
    num_classes: int = 21
    ignore_index: int = 255


@dataclass(slots=True)
class EncoderConfig:
    name: str = "vit_small"
    patch_size: int = 16
    embed_dim: int = 384
    depth: int = 8
    num_heads: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    attention_dropout: float = 0.0
    drop_path: float = 0.0
    use_cls_token: bool = True
    pretrained: bool = True  # False = 不下载 ImageNet 权重，从随机初始化开始训


@dataclass(slots=True)
class DecoderConfig:
    name: str = "mask_transformer"
    decoder_dim: int = 384
    decoder_depth: int = 2
    decoder_heads: int = 6
    decoder_mlp_ratio: float = 4.0
    dropout: float = 0.0


@dataclass(slots=True)
class OptimizerConfig:
    name: str = "adamw"
    lr: float = 1e-4          # decoder（随机初始化）的学习率
    encoder_lr: float = 1e-5  # 预训练 encoder：小 lr 微调，避免把 ImageNet 特征冲掉
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.999)


@dataclass(slots=True)
class SchedulerConfig:
    name: str = "cosine"
    warmup_epochs: int = 5
    min_lr: float = 1e-6


@dataclass(slots=True)
class TrainConfig:
    batch_size: int = 4
    epochs: int = 170
    num_workers: int = 0
    # "auto" = cuda > mps > cpu；也可显式指定 "cuda:0" / "mps" / "cpu"
    device: str = "auto"
    amp: bool = True
    seed: int = 42
    log_interval: int = 10
    save_dir: Path = Path("checkpoints")
    resume_path: Path | None = None


@dataclass(slots=True)
class SegmenterConfig:
    experiment_name: str = "segmenter_baseline"
    data: DataConfig = field(default_factory=DataConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def resolved_device(self):
        """把 ``train.device`` 的字符串（含 "auto"）解析成 ``torch.device``。"""
        from segmenter.device import resolve_device

        return resolve_device(self.train.device)

    @property
    def image_size(self) -> int:
        return self.data.image_size

    @property
    def num_classes(self) -> int:
        return self.data.num_classes

    @property
    def patch_size(self) -> int:
        return self.encoder.patch_size

    @property
    def num_patches(self) -> int:
        patches_per_side = self.image_size // self.patch_size
        return patches_per_side * patches_per_side

    def validate(self) -> None:
        if self.image_size % self.patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        if self.encoder.embed_dim % self.encoder.num_heads != 0:
            raise ValueError("encoder embed_dim must be divisible by num_heads")
        if self.decoder.decoder_dim % self.decoder.decoder_heads != 0:
            raise ValueError("decoder_dim must be divisible by decoder_heads")
        if self.data.num_classes <= 1:
            raise ValueError("num_classes must be greater than 1")
        if self.train.batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")
        if self.train.epochs <= 0:
            raise ValueError("epochs must be greater than 0")

    def to_dict(self) -> dict:
        return asdict(self)


def build_base_config() -> SegmenterConfig:
    config = SegmenterConfig()
    config.validate()
    return config
