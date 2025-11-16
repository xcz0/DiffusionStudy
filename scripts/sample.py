# scripts/sample.py

import yaml
import argparse
import torch
import torch.nn.functional as F
from torchvision.utils import save_image
from loguru import logger
from pathlib import Path

from src.diffusion_system import DiffusionSystem


def main():
    parser = argparse.ArgumentParser(
        description="Sample from a trained diffusion model."
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to the model checkpoint."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to the configuration file.",
    )
    parser.add_argument(
        "--sampler",
        type=str,
        default="ddim",
        choices=["ddpm", "ddim"],
        help="Sampler to use.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="generate/samples",
        help="Directory to save individual generated images.",
    )
    parser.add_argument(
        "--n_samples",
        type=int,
        default=None,
        help="Number of samples to generate (overrides config).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for generation to avoid memory overflow.",
    )
    parser.add_argument(
        "--save_grid",
        action="store_true",
        help="Also save a grid image (only for small number of samples).",
    )
    args = parser.parse_args()

    # Load configuration
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Initialize and load the trained system
    device = "cuda" if torch.cuda.is_available() else "cpu"
    system = DiffusionSystem(config)
    system.model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    system.to(device)
    system.eval()

    # Determine number of samples
    n_samples = (
        args.n_samples
        if args.n_samples is not None
        else config["sampling"]["n_samples"]
    )
    n_classes = config["model"]["n_cond_features"]
    batch_size = args.batch_size

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {output_dir}")

    logger.info(
        f"Generating {n_samples} samples with sampler '{args.sampler}' in batches of {batch_size}..."
    )

    all_samples = []
    generated_count = 0

    # Generate in batches to avoid memory overflow
    for batch_idx in range(0, n_samples, batch_size):
        current_batch_size = min(batch_size, n_samples - batch_idx)

        # Generate random classes for this batch
        random_classes = torch.randint(0, n_classes, (current_batch_size,))
        context = (
            F.one_hot(random_classes, num_classes=n_classes).float().to(system.device)
        )

        logger.info(
            f"Generating batch {batch_idx // batch_size + 1}/{(n_samples + batch_size - 1) // batch_size}..."
        )

        samples = system.sample(
            n_samples=current_batch_size,
            context=context,
            sampler=args.sampler,
            num_inference_steps=config["sampling"]["ddim_steps"],
            guidance_scale=config["sampling"]["guidance_scale"],
        )

        # Save individual images
        for i, img in enumerate(samples):
            img_idx = batch_idx + i
            img_path = output_dir / f"sample_{img_idx:05d}.png"
            save_image(img, img_path)
            generated_count += 1

        # Store samples for optional grid
        if args.save_grid:
            all_samples.append(samples.cpu())

        # Clear GPU cache
        if device == "cuda":
            torch.cuda.empty_cache()

    logger.success(f"Generated {generated_count} samples saved to {output_dir}")

    # Save grid if requested (only practical for small numbers)
    if args.save_grid and all_samples:
        all_samples_tensor = torch.cat(all_samples, dim=0)
        grid_path = output_dir.parent / "sample_grid.png"
        nrow = int(min(n_samples, 1024) ** 0.5)
        save_image(all_samples_tensor[:1024], grid_path, nrow=nrow)
        logger.success(f"Grid image saved to {grid_path}")


if __name__ == "__main__":
    main()
