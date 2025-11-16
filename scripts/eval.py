# scripts/eval.py

import argparse
import torch
import numpy as np
from pathlib import Path
from PIL import Image
from torchvision import transforms
from torchmetrics.image.fid import FrechetInceptionDistance
from tqdm import tqdm
from loguru import logger


def load_images_from_folder(folder_path: Path, transform, max_images: int = None):
    """
    从文件夹加载图像并转换为tensor

    Args:
        folder_path: 图像文件夹路径
        transform: 图像转换操作
        max_images: 最大加载图像数量（None表示全部加载）

    Returns:
        stacked tensor of images (N, C, H, W)
    """
    image_paths = sorted(
        list(folder_path.glob("*.png")) + list(folder_path.glob("*.jpg"))
    )

    if max_images is not None:
        image_paths = image_paths[:max_images]

    logger.info(f"Loading {len(image_paths)} images from {folder_path}...")

    images = []
    for img_path in tqdm(image_paths, desc="Loading images"):
        img = Image.open(img_path).convert("RGB")
        img_tensor = transform(img)
        images.append(img_tensor)

    return torch.stack(images)


def load_numpy_images(numpy_path: Path, transform):
    """
    从numpy文件加载图像

    Args:
        numpy_path: numpy文件路径
        transform: 图像转换操作

    Returns:
        stacked tensor of images (N, C, H, W)
    """
    logger.info(f"Loading images from numpy file: {numpy_path}...")

    # 加载numpy数组
    images_np = np.load(numpy_path)
    logger.info(f"Loaded numpy array with shape: {images_np.shape}")

    # 转换为tensor并应用transform
    images = []
    for img_np in tqdm(images_np, desc="Processing images"):
        # 假设numpy数组格式为 (H, W, C) 且值在 [0, 1] 或 [0, 255]
        img = Image.fromarray(
            (img_np * 255).astype(np.uint8)
            if img_np.max() <= 1.0
            else img_np.astype(np.uint8)
        )
        img_tensor = transform(img)
        images.append(img_tensor)

    return torch.stack(images)


def compute_fid(
    real_images: torch.Tensor,
    fake_images: torch.Tensor,
    batch_size: int = 32,
    device: str = "cuda",
):
    """
    计算FID分数

    Args:
        real_images: 真实图像tensor (N, C, H, W), 值范围 [0, 1]
        fake_images: 生成图像tensor (N, C, H, W), 值范围 [0, 1]
        batch_size: 批处理大小
        device: 计算设备

    Returns:
        FID分数
    """
    # 初始化FID计算器
    fid = FrechetInceptionDistance(feature=64, normalize=True).to(device)

    n_real = real_images.shape[0]
    n_fake = fake_images.shape[0]

    logger.info(f"Computing FID with {n_real} real images and {n_fake} fake images...")

    # 处理真实图像
    for i in tqdm(range(0, n_real, batch_size), desc="Processing real images"):
        batch = real_images[i : i + batch_size].to(device)
        # 转换为uint8 [0, 255]
        batch_uint8 = (batch * 255).clamp(0, 255).byte()
        fid.update(batch_uint8, real=True)

        # 清理GPU缓存
        if device == "cuda":
            torch.cuda.empty_cache()

    # 处理生成图像
    for i in tqdm(range(0, n_fake, batch_size), desc="Processing fake images"):
        batch = fake_images[i : i + batch_size].to(device)
        # 转换为uint8 [0, 255]
        batch_uint8 = (batch * 255).clamp(0, 255).byte()
        fid.update(batch_uint8, real=False)

        # 清理GPU缓存
        if device == "cuda":
            torch.cuda.empty_cache()

    # 计算最终FID分数
    fid_score = fid.compute()

    return fid_score.item()


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate FID score between real and generated images."
    )
    parser.add_argument(
        "--real_dir",
        type=str,
        default=None,
        help="Path to directory containing real images (png/jpg files).",
    )
    parser.add_argument(
        "--real_numpy",
        type=str,
        default="./data/sprites_1788_16x16.npy",
        help="Path to numpy file containing real images.",
    )
    parser.add_argument(
        "--fake_dir",
        type=str,
        required=True,
        help="Path to directory containing generated/fake images.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for FID computation.",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=16,
        help="Size to resize images to (images will be resized to image_size x image_size).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use for computation.",
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=None,
        help="Maximum number of images to use (for testing purposes).",
    )
    args = parser.parse_args()

    # 定义图像转换
    # FID需要图像在 [0, 1] 范围内
    transform = transforms.Compose(
        [
            transforms.Resize((args.image_size, args.image_size)),
            transforms.ToTensor(),  # 转换为 [0, 1]
        ]
    )

    # 加载真实图像
    if args.real_dir is not None:
        real_path = Path(args.real_dir)
        if not real_path.exists():
            logger.error(f"Real images directory not found: {real_path}")
            return
        real_images = load_images_from_folder(real_path, transform, args.max_images)
    else:
        # 从numpy文件加载
        real_numpy_path = Path(args.real_numpy)
        if not real_numpy_path.exists():
            logger.error(f"Real images numpy file not found: {real_numpy_path}")
            return
        real_images = load_numpy_images(real_numpy_path, transform)
        if args.max_images is not None:
            real_images = real_images[: args.max_images]

    # 加载生成图像
    fake_path = Path(args.fake_dir)
    if not fake_path.exists():
        logger.error(f"Generated images directory not found: {fake_path}")
        return
    fake_images = load_images_from_folder(fake_path, transform, args.max_images)

    # 检查是否有图像
    if real_images.shape[0] == 0:
        logger.error("No real images loaded!")
        return
    if fake_images.shape[0] == 0:
        logger.error("No fake images loaded!")
        return

    logger.info(f"Real images shape: {real_images.shape}")
    logger.info(f"Fake images shape: {fake_images.shape}")

    # 计算FID
    fid_score = compute_fid(
        real_images=real_images,
        fake_images=fake_images,
        batch_size=args.batch_size,
        device=args.device,
    )

    logger.success(f"FID Score: {fid_score:.4f}")
    print(f"\n{'=' * 50}")
    print(f"Final FID Score: {fid_score:.4f}")
    print(f"{'=' * 50}\n")


if __name__ == "__main__":
    main()
