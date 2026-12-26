"""
Generator and Discriminator architectures for the Handwritten Digits GAN.
Trained on MNIST (28x28 grayscale digit images).
"""

import torch
import torch.nn as nn

LATENT_DIM = 100
IMG_SIZE = 28
IMG_CHANNELS = 1


class Generator(nn.Module):
    """
    Takes a random noise vector (latent_dim,) and upsamples it into a
    28x28 grayscale image using transposed convolutions (DCGAN style).
    """

    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.latent_dim = latent_dim

        self.net = nn.Sequential(
            # latent_dim -> 128 x 7 x 7
            nn.Linear(latent_dim, 128 * 7 * 7),
        )

        self.conv_blocks = nn.Sequential(
            nn.BatchNorm2d(128),

            # 128 x 7 x 7 -> 128 x 14 x 14
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128, 128, 3, stride=1, padding=1),
            nn.BatchNorm2d(128, 0.8),
            nn.LeakyReLU(0.2, inplace=True),

            # 128 x 14 x 14 -> 64 x 28 x 28
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128, 64, 3, stride=1, padding=1),
            nn.BatchNorm2d(64, 0.8),
            nn.LeakyReLU(0.2, inplace=True),

            # 64 x 28 x 28 -> 1 x 28 x 28
            nn.Conv2d(64, IMG_CHANNELS, 3, stride=1, padding=1),
            nn.Tanh(),  # output in [-1, 1], matches normalized MNIST
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out = self.net(z)
        out = out.view(out.size(0), 128, 7, 7)
        img = self.conv_blocks(out)
        return img


class Discriminator(nn.Module):
    """
    Binary classifier: takes a 28x28 grayscale image and predicts whether
    it's a real MNIST digit or one produced by the Generator.
    """

    def __init__(self):
        super().__init__()

        def block(in_ch, out_ch, bn=True):
            layers = [nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1), nn.LeakyReLU(0.2, inplace=True), nn.Dropout2d(0.25)]
            if bn:
                layers.insert(1, nn.BatchNorm2d(out_ch, 0.8))
            return layers

        self.model = nn.Sequential(
            *block(IMG_CHANNELS, 16, bn=False),  # 28 -> 14
            *block(16, 32),                      # 14 -> 7
            *block(32, 64),                       # 7 -> 4
            *block(64, 128),                      # 4 -> 2
        )

        self.adv_layer = nn.Sequential(
            nn.Linear(128 * 2 * 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        out = self.model(img)
        out = out.view(out.size(0), -1)
        validity = self.adv_layer(out)
        return validity
