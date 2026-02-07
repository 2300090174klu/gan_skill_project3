import torch
import torch.nn as nn


class Generator(nn.Module):
    def __init__(self, latent_dim=100, img_channels=3):
        super(Generator, self).__init__()

        # Initial projection: 100 -> 512 * 4 * 4
        self.initial = nn.Sequential(
            nn.Linear(latent_dim, 512 * 4 * 4),
            nn.ReLU(True)
        )

        self.features = nn.Sequential(
            # Input: 512, 4, 4
            self._block(512, 256),  # 4x4 -> 8x8
            self._block(256, 128),  # 8x8 -> 16x16
            self._block(128, 64),  # 16x16 -> 32x32
            self._block(64, 32),  # 32x32 -> 64x64

            # Final Layer to get to 3 channels
            nn.Conv2d(32, img_channels, kernel_size=3, stride=1, padding=1),
            nn.Tanh()
        )

    def _block(self, in_channels, out_channels):
        """Uses PixelShuffle for smoother upscaling (removes blur/noise)"""
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, z):
        # Reshape flat latent vector to 4D tensor
        z = z.view(z.size(0), -1)
        x = self.initial(z)
        x = x.view(-1, 512, 4, 4)
        return self.features(x)