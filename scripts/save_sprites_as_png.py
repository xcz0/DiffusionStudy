"""
将 sprites_1788_16x16.npy 数据集中的所有图片保存为 PNG 文件
"""

import numpy as np
from PIL import Image
import os


def save_sprites_as_png(
    npy_path: str = "data/sprites_1788_16x16.npy", output_dir: str = "data/sprites_png"
):
    """
    将npy文件中的sprite图片保存为PNG文件

    Args:
        npy_path: npy文件路径
        output_dir: 输出目录
    """
    # 加载数据
    print(f"正在加载数据: {npy_path}")
    sprites = np.load(npy_path)
    print(f"数据形状: {sprites.shape}")

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 保存每张图片
    num_sprites = sprites.shape[0]
    print(f"开始保存 {num_sprites} 张图片到 {output_dir}/")

    for i in range(num_sprites):
        sprite = sprites[i]

        # 如果数据范围在 [-1, 1],转换到 [0, 255]
        if sprite.min() < 0:
            sprite = ((sprite + 1) * 127.5).astype(np.uint8)
        # 如果数据范围在 [0, 1],转换到 [0, 255]
        elif sprite.max() <= 1.0:
            sprite = (sprite * 255).astype(np.uint8)
        else:
            sprite = sprite.astype(np.uint8)

        # 如果是 (C, H, W) 格式,转换为 (H, W, C)
        if sprite.shape[0] in [1, 3, 4] and len(sprite.shape) == 3:
            sprite = np.transpose(sprite, (1, 2, 0))

        # 如果是单通道图片,去掉最后一维
        if sprite.shape[-1] == 1:
            sprite = sprite.squeeze(-1)

        # 创建并保存图片
        img = Image.fromarray(sprite)
        output_path = os.path.join(output_dir, f"sprite_{i:04d}.png")
        img.save(output_path)

        if (i + 1) % 1000 == 0:
            print(f"已保存 {i + 1}/{num_sprites} 张图片")

    print(f"完成! 所有图片已保存到 {output_dir}/")


if __name__ == "__main__":
    save_sprites_as_png()
