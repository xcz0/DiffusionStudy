# src/scheduler.py

import torch


class DiffusionScheduler:
    """
    管理噪声调度并提供前向过程(添加噪声)和反向过程(DDPM和DDIM的去噪步骤)的方法。
    """

    def __init__(
        self,
        timesteps: int,
        beta_start: float,
        beta_end: float,
        device: str | torch.device,
    ):
        self.timesteps = timesteps
        self.device = torch.device(device) if isinstance(device, str) else device

        # 创建线性beta调度
        self.betas = torch.linspace(beta_start, beta_end, timesteps, device=self.device)

        # 预计算alphas及其累积乘积
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

        # 预计算扩散过程 q(x_t | x_{t-1}) 的值
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        # 预计算DDPM采样的额外值
        self.sqrt_alphas = torch.sqrt(self.alphas)
        self.sqrt_one_minus_alphas_cumprod_over_sqrt_alphas = (
            torch.sqrt(1.0 - self.alphas_cumprod) / self.sqrt_alphas
        )

        # 预计算后验分布 q(x_{t-1} | x_t, x_0) 的值
        alphas_cumprod_prev = torch.cat(
            [torch.ones(1, device=self.device), self.alphas_cumprod[:-1]]
        )
        self.posterior_variance = (
            self.betas * (1.0 - alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_variance[0] = 0.0
        self.sqrt_posterior_variance = torch.sqrt(self.posterior_variance)

    def to(self, device: str | torch.device):
        """将所有预计算的张量移动到指定设备"""
        self.device = torch.device(device) if isinstance(device, str) else device
        self.betas = self.betas.to(self.device)
        self.alphas = self.alphas.to(self.device)
        self.alphas_cumprod = self.alphas_cumprod.to(self.device)
        self.sqrt_alphas_cumprod = self.sqrt_alphas_cumprod.to(self.device)
        self.sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod.to(
            self.device
        )
        self.sqrt_alphas = self.sqrt_alphas.to(self.device)
        self.sqrt_one_minus_alphas_cumprod_over_sqrt_alphas = (
            self.sqrt_one_minus_alphas_cumprod_over_sqrt_alphas.to(self.device)
        )
        self.posterior_variance = self.posterior_variance.to(self.device)
        self.sqrt_posterior_variance = self.sqrt_posterior_variance.to(self.device)
        return self

    def _get_tensor_values(
        self, tensor: torch.Tensor, t: torch.Tensor, x_shape: tuple
    ) -> torch.Tensor:
        """从1D张量tensor中提取给定时间步t的值，并将其 reshape 成 (batch_size, 1, 1, 1)，以便能与形状为 (batch_size, C, H, W) 的图像张量进行广播运算。"""
        batch_size = t.shape[0]
        out = tensor.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

    def add_noise(
        self, x_0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        """
        执行前向扩散过程: x_t = √α_t * x_0 + √(1 - α_t) * ε。
        """
        sqrt_alphas_cumprod_t = self._get_tensor_values(
            self.sqrt_alphas_cumprod, t, x_0.shape
        )
        sqrt_one_minus_alphas_cumprod_t = self._get_tensor_values(
            self.sqrt_one_minus_alphas_cumprod, t, x_0.shape
        )

        return sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise

    def step_ddpm(
        self, x_t: torch.Tensor, t: torch.Tensor, pred_noise: torch.Tensor
    ) -> torch.Tensor:
        """
        执行DDPM采样的单个反向步骤: p(x_{t-1} | x_t)。
        """
        sqrt_alpha_t = self._get_tensor_values(self.sqrt_alphas, t, x_t.shape)
        sqrt_one_minus_alphas_cumprod_over_sqrt_alpha_t = self._get_tensor_values(
            self.sqrt_one_minus_alphas_cumprod_over_sqrt_alphas, t, x_t.shape
        )

        # 使用预计算的值计算后验分布的均值
        mean = (1 / sqrt_alpha_t) * (
            x_t - sqrt_one_minus_alphas_cumprod_over_sqrt_alpha_t * pred_noise
        )

        # 添加噪声以实现随机性(最后一步除外)
        if (t == 0).all():
            return mean

        z = torch.randn_like(x_t)
        z[t == 0] = 0.0

        variance = self._get_tensor_values(self.sqrt_posterior_variance, t, x_t.shape)

        return mean + variance * z

    def step_ddim(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        t_prev: torch.Tensor,
        pred_noise: torch.Tensor,
    ) -> torch.Tensor:
        """
        执行DDIM采样的单个反向步骤。此过程是确定性的。
        """
        # 获取当前和前一个时间步的alpha累积乘积
        alpha_cumprod_t = self._get_tensor_values(self.alphas_cumprod, t, x_t.shape)
        alpha_cumprod_t_prev = self._get_tensor_values(
            self.alphas_cumprod, t_prev, x_t.shape
        )

        # 估计原始样本(x0)
        pred_x0 = (x_t - torch.sqrt(1 - alpha_cumprod_t) * pred_noise) / torch.sqrt(
            alpha_cumprod_t
        )

        # 获取指向x_t的方向
        dir_xt = torch.sqrt(1 - alpha_cumprod_t_prev) * pred_noise

        # 组合以获得前一个样本
        x_prev = torch.sqrt(alpha_cumprod_t_prev) * pred_x0 + dir_xt

        return x_prev
