import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from segmenter.config import build_base_config
from segmenter.model import Segmenter
from segmenter.train_step import train_step
from segmenter.dataset import SegmentionDataset
from segmenter.losses import cross_entropy_loss, dice_loss, focal_loss
from segmenter.metrics import pixel_accuracy, dice_score, miou_score

config = build_base_config()
config.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

