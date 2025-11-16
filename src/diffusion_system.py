# src/diffusion_system.py

from tqdm import tqdm

import torch
import torch.nn.functional as F

from lightning import LightningModule
from torchmetrics.image.fid import FrechetInceptionDistance

from src.models.unet import ContextUnet
from .scheduler import DiffusionScheduler


class DiffusionSystem(LightningModule):
    """
    扩散模型的 PyTorch Lightning 系统
    封装了完整的扩散模型，包括 U-Net、调度器以及训练/采样逻辑。
    """

    def __init__(self, config: dict):
        super().__init__()
        self.save_hyperparameters(config)
        self.config = config

        # 初始化上下文条件 U-Net 模型
        self.model = ContextUnet(
            in_channels=config["data"]["channels"],
            n_feat=config["model"]["n_features"],
            n_cfeat=config["model"]["n_cond_features"],
            height=config["data"]["image_size"],
        )
        # 初始化扩散过程调度器（管理噪声添加和去噪过程）
        self.scheduler = DiffusionScheduler(
            timesteps=config["diffusion"]["timesteps"],
            beta_start=config["diffusion"]["beta_start"],
            beta_end=config["diffusion"]["beta_end"],
            device=self.device,
        )
        self.fid = FrechetInceptionDistance(feature=64, normalize=True)

    def on_train_start(self):
        # 确保调度器与模型在同一设备上
        self.scheduler.to(self.device)

        # 使用torch.compile加速模型（PyTorch 2.0+）
        if hasattr(torch, "compile") and self.config["training"].get(
            "compile_model", False
        ):
            self.model = torch.compile(self.model)

    def training_step(self, batch, batch_idx):
        x_0, c = batch  # x_0: 原始图像, c: 条件向量（如类别标签）

        # 确保条件向量是浮点类型（处理混合精度训练）
        c = c.float()

        # --- 无分类器引导（Classifier-Free Guidance）训练 ---
        # 以 cond_dropout_prob 的概率丢弃条件信息,训练模型同时学习条件和无条件生成
        # 这是实现 CFG 的关键：模型需要能够在有/无条件下都能预测噪声
        keep_prob = 1 - self.config["training"]["cond_dropout_prob"]
        context_mask = torch.bernoulli(
            torch.full((c.shape[0],), keep_prob, dtype=torch.float32, device=c.device)
        )
        c = c * context_mask.unsqueeze(1)  # 将部分样本的条件置零

        # 步骤 1: 随机采样时间步 t 和高斯噪声
        t = torch.randint(
            0, self.scheduler.timesteps, (x_0.shape[0],), device=self.device
        )
        noise = torch.randn_like(x_0)  # 标准高斯噪声 ε ~ N(0, I)

        # 步骤 2: 根据前向扩散过程，向原始图像添加噪声得到 x_t
        # x_t = sqrt(α_t) * x_0 + sqrt(1 - α_t) * ε
        x_t = self.scheduler.add_noise(x_0, t, noise)

        # 步骤 3: 使用模型预测添加的噪声
        pred_noise = self.model(x_t, t.float() / self.scheduler.timesteps, c=c)

        # 步骤 4: 计算预测噪声与真实噪声之间的均方误差损失
        loss = F.mse_loss(pred_noise, noise)

        self.log(
            "train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True
        )
        return loss

    def on_before_optimizer_step(self, optimizer):
        # 梯度裁剪以防止梯度爆炸
        if self.config["training"].get("gradient_clip_val", 0) > 0:
            torch.nn.utils.clip_grad_norm_(
                self.parameters(), self.config["training"]["gradient_clip_val"]
            )

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.config["training"]["learning_rate"],
            weight_decay=self.config["training"].get("weight_decay", 1e-4),
        )

        # 添加余弦退火学习率调度器以提高收敛速度和稳定性
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.config["training"]["epochs"],
            eta_min=self.config["training"].get("min_lr", 1e-6),
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }

    @torch.no_grad()
    def sample(
        self,
        n_samples: int,
        context: torch.Tensor,
        sampler: str = "ddpm",
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        show_progress: bool = True,
    ) -> torch.Tensor:
        """
        从扩散模型生成样本（反向去噪过程）

        Args:
            n_samples: 生成样本的数量
            context: 条件生成的上下文向量（如类别标签）
            sampler: 采样器类型，"ddpm" 或 "ddim"
            num_inference_steps: DDIM 采样步数（DDPM 会忽略此参数）
            guidance_scale: 无分类器引导强度，值越大生成结果越符合条件
        """
        self.model.eval()

        # 确保调度器在正确的设备上
        self.scheduler.to(self.device)

        # 确保条件向量是浮点类型并在正确的设备上
        context = context.to(self.device).float()

        # 步骤 1: 从纯高斯噪声开始 x_T ~ N(0, I)
        x_t = torch.randn(
            n_samples,
            self.config["data"]["channels"],
            self.config["data"]["image_size"],
            self.config["data"]["image_size"],
            device=self.device,
        )

        # 步骤 2: 创建无条件上下文（全零向量）用于 CFG
        uncond_context = torch.zeros_like(context)
        context_pairs = torch.cat([context, uncond_context], dim=0)

        # 步骤 3: 根据选择的采样器获取时间步序列和对应的去噪函数
        timesteps = self._get_timesteps(sampler, num_inference_steps)
        step_fn = self._get_step_function(sampler)

        # 步骤 4: 逐步去噪,从 t=T 到 t=0
        for i, t_int in enumerate(
            tqdm(timesteps, desc="采样中", disable=not show_progress)
        ):
            t = torch.full((n_samples,), t_int, device=self.device)
            t_normalized = t.float() / self.scheduler.timesteps  # 归一化到 [0, 1]

            # --- 无分类器引导（Classifier-Free Guidance）---
            model_input = torch.cat([x_t, x_t], dim=0)
            t_guided = torch.cat([t_normalized, t_normalized], dim=0)
            pred_noise_cond, pred_noise_uncond = self.model(
                model_input,
                t_guided,
                c=context_pairs,
            ).chunk(2)
            pred_noise = pred_noise_uncond + guidance_scale * (
                pred_noise_cond - pred_noise_uncond
            )

            # 步骤 5: 执行一步反向去噪，x_t -> x_{t-1}
            x_t = step_fn(x_t, t, pred_noise, timesteps, i)

        self.model.train()

        # 步骤 6: 将图像从 [-1, 1] 反归一化到 [0, 1]
        return (x_t.clamp(-1, 1) + 1) / 2

    def _get_timesteps(self, sampler: str, num_inference_steps: int):
        """根据选择的采样器获取时间步序列"""
        sampler_configs = {
            # DDPM: 使用所有时间步，从 T-1 到 0 逐步去噪
            "ddpm": lambda: range(self.scheduler.timesteps - 1, -1, -1),
            # DDIM: 可以跳过时间步，实现快速采样（如只用 50 步而不是 1000 步）
            "ddim": lambda: torch.linspace(
                start=self.scheduler.timesteps - 1,
                end=0,
                steps=num_inference_steps,
                dtype=torch.long,
                device=self.device,
            ),
        }

        if sampler not in sampler_configs:
            raise ValueError(f"Unknown sampler: {sampler}. Choose 'ddpm' or 'ddim'.")

        return sampler_configs[sampler]()

    def _get_step_function(self, sampler: str):
        """根据选择的采样器获取对应的去噪步进函数"""

        def step_ddpm(x_t, t, pred_noise, timesteps, i):
            """DDPM 去噪步骤：使用马尔可夫链逐步去噪"""
            return self.scheduler.step_ddpm(x_t, t, pred_noise)

        def step_ddim(x_t, t, pred_noise, timesteps, i):
            """DDIM 去噪步骤：使用确定性采样，可以跳过时间步"""
            if i < len(timesteps) - 1:
                t_prev_value = timesteps[i + 1]  # 下一个时间步
            else:
                t_prev_value = 0  # 最后一步
            # 创建与 t 相同形状的 t_prev 张量
            t_prev = torch.full_like(t, t_prev_value)
            return self.scheduler.step_ddim(x_t, t, t_prev, pred_noise)

        step_functions = {
            "ddpm": step_ddpm,
            "ddim": step_ddim,
        }

        return step_functions[sampler]

    def validation_step(self, batch, batch_idx):
        real_images, c = batch
        n_samples = real_images.shape[0]

        fake_images = self.sample(
            n_samples=n_samples,
            context=c,
            sampler="ddim",
            num_inference_steps=self.config["sampling"].get("val_ddim_steps", 50),
            guidance_scale=self.config["sampling"]["guidance_scale"],
            show_progress=False,
        )

        real_images_uint8 = ((real_images + 1) / 2 * 255).clamp(0, 255).byte()
        fake_images_uint8 = (fake_images * 255).clamp(0, 255).byte()

        self.fid.update(real_images_uint8, real=True)
        self.fid.update(fake_images_uint8, real=False)

    def on_validation_epoch_end(self):
        fid_score = self.fid.compute()
        self.log("val_fid", fid_score, prog_bar=True, logger=True)
        self.fid.reset()
