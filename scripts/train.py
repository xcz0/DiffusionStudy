# scripts/train.py

import argparse

import torch
import yaml
from lightning import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor

from src.data.datamodule import SpriteDataModule
from src.diffusion_system import DiffusionSystem


def main():
    # 设置matmul精度以充分利用Tensor Cores
    torch.set_float32_matmul_precision("medium")
    parser = argparse.ArgumentParser(description="Train a diffusion model.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to the configuration file.",
    )
    args = parser.parse_args()

    # Load configuration
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Initialize DataModule and LightningSystem
    datamodule = SpriteDataModule(config)
    system = DiffusionSystem(config)

    # Configure callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=config["training"]["checkpoint_dir"],
        filename="diffusion-{epoch:02d}-{train_loss:.2f}",
        save_top_k=3,
        monitor="train_loss",
        mode="min",
        every_n_epochs=config["training"]["checkpoint_every_n_epochs"],
    )
    lr_monitor = LearningRateMonitor(logging_interval="step")

    # Initialize Trainer
    trainer = Trainer(
        max_epochs=config["training"]["epochs"],
        accelerator=config["training"]["accelerator"],
        devices=config["training"]["devices"],
        precision=config["training"]["precision"],
        log_every_n_steps=config["training"]["log_every_n_steps"],
        callbacks=[checkpoint_callback, lr_monitor],
        val_check_interval=config["training"].get("val_check_interval", 1.0),
        gradient_clip_val=config["training"].get("gradient_clip_val", 0),
        deterministic=False,  # 允许非确定性操作以提高性能
        benchmark=True,  # 启用cudnn benchmark以自动优化卷积算法
    )

    # Start training
    trainer.fit(system, datamodule)


if __name__ == "__main__":
    main()
