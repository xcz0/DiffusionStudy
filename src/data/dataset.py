# src/data/dataset.py

from typing import Callable, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from loguru import logger


class SpriteDataset(Dataset):
    """Custom dataset for loading sprite images and labels."""

    def __init__(
        self,
        sprite_path: str,
        label_path: str,
        transform: Callable,
        null_context: bool = False,
    ):
        self.sprites = np.load(sprite_path)
        self.labels = np.load(label_path)
        self.transform = transform
        self.null_context = null_context

        logger.info(f"Loaded sprites with shape: {self.sprites.shape}")
        logger.info(f"Loaded labels with shape: {self.labels.shape}")

    def __len__(self) -> int:
        return len(self.sprites)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image = self.transform(self.sprites[idx])

        if self.null_context:
            label = torch.tensor(0, dtype=torch.int64)
        else:
            label = torch.tensor(self.labels[idx], dtype=torch.int64)

        return image, label
