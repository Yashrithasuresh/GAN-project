"""
Generate new handwritten digit images from a trained Generator checkpoint.

Usage:
    python generate.py --checkpoint ./checkpoints/generator_epoch50.pt --num-images 25
"""

import argparse
import os

import torch
from torchvision.utils import save_image

from models import Generator, LATENT_DIM

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main(checkpoint: str, num_images: int, out_path: str):
    generator = Generator().to(DEVICE)
    generator.load_state_dict(torch.load(checkpoint, map_location=DEVICE))
    generator.eval()

    with torch.no_grad():
        z = torch.randn(num_images, LATENT_DIM, device=DEVICE)
        imgs = generator(z)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    nrow = int(num_images ** 0.5) or 1
    save_image(imgs, out_path, nrow=nrow, normalize=True)
    print(f"Saved {num_images} generated digits to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to a saved generator .pt file")
    parser.add_argument("--num-images", type=int, default=25)
    parser.add_argument("--out", type=str, default="./generated/output.png")
    args = parser.parse_args()

    main(args.checkpoint, args.num_images, args.out)
