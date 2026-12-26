"""
Handwritten Digits Generator (DCGAN on MNIST) - single-file version.

Setup:
    pip install torch torchvision

Train:
    python digits_gan.py train --epochs 50 --batch-size 128

Generate new digits from a trained checkpoint:
    python digits_gan.py generate --checkpoint ./checkpoints/generator_epoch50.pt --num-images 25

Outputs:
    ./samples/epoch_XXX.png      sample grid saved after every epoch
    ./checkpoints/*.pt           model weights saved every 10 epochs
    ./generated/output.png       result of the generate command
"""

import argparse
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image

LATENT_DIM = 100
IMG_CHANNELS = 1
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
class Generator(nn.Module):
    """Noise vector (LATENT_DIM,) -> 28x28 grayscale image."""

    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 128 * 7 * 7)
        self.conv_blocks = nn.Sequential(
            nn.BatchNorm2d(128),
            # 7x7 -> 14x14
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128, 128, 3, stride=1, padding=1),
            nn.BatchNorm2d(128, 0.8),
            nn.LeakyReLU(0.2, inplace=True),
            # 14x14 -> 28x28
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128, 64, 3, stride=1, padding=1),
            nn.BatchNorm2d(64, 0.8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, IMG_CHANNELS, 3, stride=1, padding=1),
            nn.Tanh(),  # output in [-1, 1], matches normalized MNIST
        )

    def forward(self, z):
        out = self.fc(z).view(z.size(0), 128, 7, 7)
        return self.conv_blocks(out)


class Discriminator(nn.Module):
    """28x28 grayscale image -> probability that it is a real MNIST digit."""

    def __init__(self):
        super().__init__()

        def block(in_ch, out_ch, bn=True):
            layers = [
                nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Dropout2d(0.25),
            ]
            if bn:
                layers.insert(1, nn.BatchNorm2d(out_ch, 0.8))
            return layers

        self.model = nn.Sequential(
            *block(IMG_CHANNELS, 16, bn=False),  # 28 -> 14
            *block(16, 32),                      # 14 -> 7
            *block(32, 64),                      # 7 -> 4
            *block(64, 128),                     # 4 -> 2
        )
        self.adv_layer = nn.Sequential(nn.Linear(128 * 2 * 2, 1), nn.Sigmoid())

    def forward(self, img):
        out = self.model(img).view(img.size(0), -1)
        return self.adv_layer(out)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def get_dataloader(batch_size: int) -> DataLoader:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),  # scale to [-1, 1]
    ])
    dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)


def save_sample_grid(generator, epoch, out_dir, n=25):
    generator.eval()
    with torch.no_grad():
        imgs = generator(torch.randn(n, LATENT_DIM, device=DEVICE))
    os.makedirs(out_dir, exist_ok=True)
    save_image(imgs, os.path.join(out_dir, f"epoch_{epoch:03d}.png"), nrow=5, normalize=True)
    generator.train()


def train(epochs, batch_size, lr, sample_dir, ckpt_dir):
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

            # Train Generator
            opt_g.zero_grad()
            gen_imgs = generator(torch.randn(bs, LATENT_DIM, device=DEVICE))
            g_loss = adversarial_loss(discriminator(gen_imgs), valid)
            g_loss.backward()
            opt_g.step()

            # Train Discriminator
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


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------
def generate(checkpoint, num_images, out_path):
    generator = Generator().to(DEVICE)
    generator.load_state_dict(torch.load(checkpoint, map_location=DEVICE))
    generator.eval()

    with torch.no_grad():
        imgs = generator(torch.randn(num_images, LATENT_DIM, device=DEVICE))

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    nrow = int(num_images ** 0.5) or 1
    save_image(imgs, out_path, nrow=nrow, normalize=True)
    print(f"Saved {num_images} generated digits to {out_path}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Handwritten digits GAN (MNIST)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train the GAN on MNIST")
    p_train.add_argument("--epochs", type=int, default=50)
    p_train.add_argument("--batch-size", type=int, default=128)
    p_train.add_argument("--lr", type=float, default=0.0002)
    p_train.add_argument("--sample-dir", type=str, default="./samples")
    p_train.add_argument("--ckpt-dir", type=str, default="./checkpoints")

    p_gen = sub.add_parser("generate", help="Generate digits from a trained generator")
    p_gen.add_argument("--checkpoint", type=str, required=True)
    p_gen.add_argument("--num-images", type=int, default=25)
    p_gen.add_argument("--out", type=str, default="./generated/output.png")

    args = parser.parse_args()
    print(f"Using device: {DEVICE}")

    if args.command == "train":
        train(args.epochs, args.batch_size, args.lr, args.sample_dir, args.ckpt_dir)
    else:
        generate(args.checkpoint, args.num_images, args.out)


if __name__ == "__main__":
    main()
