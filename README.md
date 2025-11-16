# Diffusion Study

基于 PyTorch Lightning 的扩散模型（Diffusion Model）实现，支持条件生成和快速采样。

## 项目结构

```
.
├── configs/
│   └── default.yaml           # 配置文件
├── data/
│   ├── sprites_1788_16x16.npy       # 训练数据
│   └── sprite_labels_nc_1788_16x16.npy  # 标签数据
├── scripts/
│   ├── train.py              # 训练脚本
│   ├── sample.py             # 采样生成脚本
│   ├── eval.py               # FID评估脚本
│   └── interpolate_concepts.py  # 概念插值脚本
├── src/
│   ├── diffusion_system.py   # 扩散系统主类
│   ├── scheduler.py           # 噪声调度器
│   ├── models/
│   │   └── unet.py           # U-Net模型
│   └── data/
│       ├── dataset.py         # 数据集类
│       └── datamodule.py      # Lightning数据模块
└── weights/                   # 模型权重保存目录
```

## 安装依赖

```bash
# 使用 uv（推荐）
uv sync

# 或使用 pip
pip install -e .
```

主要依赖：
- PyTorch
- PyTorch Lightning
- torchmetrics
- torchvision
- numpy
- loguru
- PyYAML

## 使用方法

### 1. 训练模型

```bash
python scripts/train.py --config configs/default.yaml
```

训练参数可在 `configs/default.yaml` 中配置：
- `training.epochs`: 训练轮数
- `training.batch_size`: 批次大小
- `training.learning_rate`: 学习率
- `diffusion.timesteps`: 扩散步数
- `model.n_features`: U-Net特征维度
- `model.n_cond_features`: 条件向量维度（类别数）

训练过程会：
- 自动保存checkpoints到 `weights/` 目录
- 每隔N个epoch保存一次模型
- 记录训练日志到 `lightning_logs/`
- 在验证集上计算FID分数

### 2. 生成图像

#### 生成少量样本（网格图）

```bash
python scripts/sample.py \
    --checkpoint weights/model_trained.pth \
    --config configs/default.yaml \
    --sampler ddim \
    --output_dir generate/samples \
    --save_grid
```

#### 生成大量图像（用于评估）

生成1788张图像（与数据集同样多）：

```bash
python scripts/sample.py \
    --checkpoint weights/model_trained.pth \
    --config configs/default.yaml \
    --sampler ddim \
    --n_samples 1788 \
    --batch_size 32 \
    --output_dir generate/samples_1788
```

参数说明：
- `--checkpoint`: 模型权重文件路径（必需）
- `--config`: 配置文件路径
- `--sampler`: 采样器类型，可选 `ddpm` 或 `ddim`（推荐）
- `--n_samples`: 生成图像数量（默认从配置文件读取）
- `--batch_size`: 批次大小，避免内存溢出（默认32）
- `--output_dir`: 输出目录（默认 `generate/samples`）
- `--save_grid`: 是否同时保存网格预览图

采样器对比：
- **DDPM**: 标准采样，需要所有扩散步数（如500步），速度较慢但质量高
- **DDIM**: 快速采样，可以跳过步数（如50步），速度快且质量接近

### 3. 评估FID分数

计算生成图像与真实图像之间的FID（Fréchet Inception Distance）分数：

```bash
python scripts/eval.py \
    --real_numpy ./data/sprites_1788_16x16.npy \
    --fake_dir generate/samples_1788 \
    --batch_size 32 \
    --image_size 16
```

或者使用图像文件夹：

```bash
python scripts/eval.py \
    --real_dir path/to/real/images \
    --fake_dir generate/samples_1788 \
    --batch_size 32 \
    --image_size 16
```

参数说明：
- `--real_numpy`: 真实图像的numpy文件路径
- `--real_dir`: 真实图像文件夹路径（与real_numpy二选一）
- `--fake_dir`: 生成图像文件夹路径（必需）
- `--batch_size`: 批次大小（默认32）
- `--image_size`: 图像尺寸（默认16）
- `--device`: 计算设备，`cuda` 或 `cpu`
- `--max_images`: 最大使用图像数（用于测试）

FID分数越低表示生成质量越好：
- **FID < 10**: 优秀
- **FID 10-50**: 良好
- **FID > 50**: 需要改进

### 4. 概念插值

在不同类别之间进行插值生成：

```bash
python scripts/interpolate_concepts.py \
    --checkpoint weights/model_trained.pth \
    --config configs/default.yaml
```

## 完整工作流程示例

```bash
# 1. 训练模型
python scripts/train.py --config configs/default.yaml

# 2. 生成1788张图像用于评估
python scripts/sample.py \
    --checkpoint weights/model_trained.pth \
    --n_samples 1788 \
    --batch_size 32 \
    --output_dir generate/eval_samples

# 3. 计算FID分数
python scripts/eval.py \
    --real_numpy ./data/sprites_1788_16x16.npy \
    --fake_dir generate/eval_samples \
    --batch_size 32

# 4. 生成少量样本查看效果
python scripts/sample.py \
    --checkpoint weights/model_trained.pth \
    --n_samples 64 \
    --save_grid \
    --output_dir generate/preview
```

## 配置说明

编辑 `configs/default.yaml` 以自定义训练和采样参数：

```yaml
# 数据配置
data:
  sprite_path: "./data/sprites_1788_16x16.npy"
  label_path: "./data/sprite_labels_nc_1788_16x16.npy"
  image_size: 16
  channels: 3

# 模型配置
model:
  n_features: 64          # U-Net基础特征维度
  n_cond_features: 5      # 条件向量维度（类别数）

# 扩散过程配置
diffusion:
  timesteps: 500          # 扩散总步数
  beta_start: 0.0001      # 噪声调度起始值
  beta_end: 0.02          # 噪声调度结束值

# 训练配置
training:
  epochs: 100
  batch_size: 128
  learning_rate: 0.001
  cond_dropout_prob: 0.1  # 无分类器引导的dropout概率

# 采样配置
sampling:
  n_samples: 32
  guidance_scale: 7.5     # 引导强度（越大越符合条件）
  ddim_steps: 50          # DDIM采样步数
```

## 技术特性

- ✅ **条件生成**: 支持类别条件的图像生成
- ✅ **无分类器引导**: 通过CFG提高生成质量
- ✅ **快速采样**: DDIM采样器大幅减少推理时间
- ✅ **批量生成**: 支持大规模图像生成
- ✅ **FID评估**: 使用torchmetrics进行标准化评估
- ✅ **混合精度训练**: 使用16-bit混合精度加速训练
- ✅ **Lightning框架**: 基于PyTorch Lightning的现代化实现

## 参考资料

- [Denoising Diffusion Probabilistic Models (DDPM)](https://arxiv.org/abs/2006.11239)
- [Denoising Diffusion Implicit Models (DDIM)](https://arxiv.org/abs/2010.02502)
- [Classifier-Free Guidance](https://arxiv.org/abs/2207.12598)

## License

MIT License
