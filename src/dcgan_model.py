import torch
import torch.nn as nn
from generator import Generator
from discriminator import Discriminator


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class DCGAN:
    def __init__(self, latent_dim=100, img_channels=3, device="cpu"):
        self.device = device

        # ✅ Clear & explicit naming
        self.generator = Generator(latent_dim, img_channels).to(device)
        self.discriminator = Discriminator(img_channels).to(device)

        # Weight initialization
        self.generator.apply(weights_init)
        self.discriminator.apply(weights_init)

        # Loss function
        self.criterion = nn.BCELoss()

        # Optimizers
        self.opt_G = torch.optim.Adam(
            self.generator.parameters(),
            lr=0.0002,
            betas=(0.5, 0.999)
        )

        self.opt_D = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=0.0002,
            betas=(0.5, 0.999)
        )
