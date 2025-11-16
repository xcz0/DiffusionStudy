# scripts/interpolate_concepts.py

import yaml
import argparse
import torch
from torchvision.utils import save_image
from loguru import logger

from src.diffusion_system import DiffusionSystem


def main():
    parser = argparse.ArgumentParser(description="Demonstrate concept interpolation.")
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to the model checkpoint."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_config.yaml",
        help="Path to the configuration file.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="outputs/generated_images/interpolation.png",
        help="Path to save the generated image grid.",
    )
    args = parser.parse_args()

    # Load configuration
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    system = DiffusionSystem.load_from_checkpoint(args.checkpoint, config=config)
    system.to("cuda" if torch.cuda.is_available() else "cpu")
    system.eval()

    # --- Define mixed contexts ---
    # hero, non-hero, food, spell, side-facing
    context = (
        torch.tensor(
            [
                [1, 0, 0, 0, 0],  # Pure "hero"
                [1, 0, 0.5, 0, 0],  # 50% "hero", 50% "food" -> a hero eating?
                [0, 0, 1, 0, 0],  # Pure "food"
                [0, 0, 0, 0, 1],  # Pure "side-facing"
                [1, 0, 0, 0, 1],  # "hero" AND "side-facing"
                [0, 0, 0.5, 0.5, 0],  # 50% "food", 50% "spell" -> magic food?
                [1, 0, 0, 1, 0],  # "hero" AND "spell" -> a magic hero
                [1, 1, 0, 0, 0],  # Contradictory: "hero" AND "non-hero"
            ]
        )
        .float()
        .to(system.device)
    )

    n_samples = context.shape[0]
    logger.info(f"Generating {n_samples} interpolated samples...")

    samples = system.sample(
        n_samples=n_samples,
        context=context,
        sampler="ddim",
        num_inference_steps=config["sampling"]["ddim_steps"],
        guidance_scale=config["sampling"]["guidance_scale"],
    )

    save_image(samples, args.output_path, nrow=n_samples)
    logger.success(f"Interpolated samples saved to {args.output_path}")


if __name__ == "__main__":
    main()
