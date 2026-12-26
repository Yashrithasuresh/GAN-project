"""
Train a DCGAN on MNIST to generate realistic handwritten digits.

Usage:
    python train.py --epochs 50 --batch-size 128

Outputs:
    - Sample generated digit grids saved to ./samples/epoch_XXX.png
    - Model checkpoints saved to ./checkpoints/
"""

import argparse
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image

from models import Generator, Discriminator, LATENT_DIM

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_dataloader(batch_size: int) -> DataLoader:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),  # scale to [-1, 1] to match Tanh output
    ])
    dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)


def save_sample_grid(generator: Generator, epoch: int, out_dir: str, n: int = 25):
    generator.eval()
    with torch.no_grad():
        z = torch.randn(n, LATENT_DIM, device=DEVICE)
        imgs = generator(z)
    os.makedirs(out_dir, exist_ok=True)
    save_image(imgs, os.path.join(out_dir, f"epoch_{epoch:03d}.png"), nrow=5, normalize=True)
    generator.train()


def train(epochs: int, batch_size: int, lr: float, sample_dir: str, ckpt_dir: str):
    dataloader = get_dataloader(batch_size)

    generator = Generator().to(DEVICE)
    discriminator = Discriminator().to(DEVICE)

    adversarial_loss = nn.BCELoss()

    opt_g = torch.optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

    os.makedirs(ckpt_dir, exist_ok=True)

    for epoch in range(1, epochs + 1):
        for i, (real_imgs, _) in enumerate(dataloader):
            real_imgs = real_imgs.to(DEVICE)
            bs = real_imgs.size(0)

            valid = torch.ones(bs, 1, device=DEVICE)
            fake = torch.zeros(bs, 1, device=DEVICE)

            # ---- Train Generator ----
            opt_g.zero_grad()
            z = torch.randn(bs, LATENT_DIM, device=DEVICE)
            gen_imgs = generator(z)
            g_loss = adversarial_loss(discriminator(gen_imgs), valid)
            g_loss.backward()
            opt_g.step()

            # ---- Train Discriminator ----
            opt_d.zero_grad()
            real_loss = adversarial_loss(discriminator(real_imgs), valid)
            fake_loss = adversarial_loss(discriminator(gen_imgs.detach()), fake)
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            opt_d.step()

            if i % 200 == 0:
                print(f"[Epoch {epoch}/{epochs}] [Batch {i}/{len(dataloader)}] "
                      f"[D loss: {d_loss.item():.4f}] [G loss: {g_loss.item():.4f}]")

        save_sample_grid(generator, epoch, sample_dir)

        if epoch % 10 == 0 or epoch == epochs:
            torch.save(generator.state_dict(), os.path.join(ckpt_dir, f"generator_epoch{epoch}.pt"))
            torch.save(discriminator.state_dict(), os.path.join(ckpt_dir, f"discriminator_epoch{epoch}.pt"))
            print(f"Saved checkpoint at epoch {epoch}")

    print("Training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--sample-dir", type=str, default="./samples")
    parser.add_argument("--ckpt-dir", type=str, default="./checkpoints")
    args = parser.parse_args()

    print(f"Using device: {DEVICE}")
    train(args.epochs, args.batch_size, args.lr, args.sample_dir, args.ckpt_dir)
