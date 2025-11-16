# src/data/datamodule.py

from typing import Optional

from torch.utils.data import DataLoader
from torchvision import transforms
from lightning import LightningDataModule


from src.data.dataset import SpriteDataset


class SpriteDataModule(LightningDataModule):
    """
    PyTorch Lightning DataModule to handle data loading for the sprite dataset.
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.save_hyperparameters(config)

        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),  # From [0, 255] to [0.0, 1.0]
                transforms.Normalize((0.5,), (0.5,)),  # From [0.0, 1.0] to [-1.0, 1.0]
            ]
        )
        self.dataset = None

    def setup(self, stage: Optional[str] = None):
        """Called on every GPU."""
        if self.dataset is None:
            self.dataset = SpriteDataset(
                sprite_path=self.config["data"]["sprite_path"],
                label_path=self.config["data"]["label_path"],
                transform=self.transform,
            )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.dataset,
            batch_size=self.config["training"]["batch_size"],
            shuffle=True,
            num_workers=self.config["data"]["num_workers"],
            pin_memory=True,
            persistent_workers=True
            if self.config["data"]["num_workers"] > 0
            else False,
            prefetch_factor=2 if self.config["data"]["num_workers"] > 0 else None,
        )

    # Optional: For this simple project, we can reuse the training set for validation
    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.dataset,
            batch_size=self.config["training"]["batch_size"],
            shuffle=False,
            num_workers=self.config["data"]["num_workers"],
            pin_memory=True,
            persistent_workers=True
            if self.config["data"]["num_workers"] > 0
            else False,
            prefetch_factor=2 if self.config["data"]["num_workers"] > 0 else None,
        )
