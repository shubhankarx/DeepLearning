import torch
import torch.nn as nn

class ConvAE(nn.Module):
    def __init__(self, in_ch: int, latent_dim: int, img_size: int = 28):
        super().__init__()
        self.in_ch = in_ch
        self.latent_dim = latent_dim
        self.img_size = img_size

        if img_size == 28:  # Fashion-MNIST
            # 28 -> 14 -> 7
            self.encoder = nn.Sequential(
                nn.Conv2d(in_ch, 32, 4, 2, 1),  # 28->14
                nn.ReLU(True),
                nn.Conv2d(32, 64, 4, 2, 1),     # 14->7
                nn.ReLU(True),
                nn.Flatten(),
                nn.Linear(64 * 7 * 7, latent_dim)
            )

            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, 64 * 7 * 7),
                nn.ReLU(True),
                nn.Unflatten(1, (64, 7, 7)),
                nn.ConvTranspose2d(64, 32, 4, 2, 1),  # 7->14
                nn.ReLU(True),
                nn.ConvTranspose2d(32, in_ch, 4, 2, 1),  # 14->28
                nn.Tanh()
            )

        elif img_size == 32:  # CIFAR-100
            # 32 -> 16 -> 8 -> 4
            self.encoder = nn.Sequential(
                nn.Conv2d(in_ch, 32, 4, 2, 1),   # 32->16
                nn.ReLU(True),
                nn.Conv2d(32, 64, 4, 2, 1),      # 16->8
                nn.ReLU(True),
                nn.Conv2d(64, 128, 4, 2, 1),     # 8->4
                nn.ReLU(True),
                nn.Flatten(),
                nn.Linear(128 * 4 * 4, latent_dim)
            )

            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, 128 * 4 * 4),
                nn.ReLU(True),
                nn.Unflatten(1, (128, 4, 4)),
                nn.ConvTranspose2d(128, 64, 4, 2, 1),  # 4->8
                nn.ReLU(True),
                nn.ConvTranspose2d(64, 32, 4, 2, 1),   # 8->16
                nn.ReLU(True),
                nn.ConvTranspose2d(32, in_ch, 4, 2, 1),  # 16->32
                nn.Tanh()
            )

        self.apply(init_weights)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z)

def init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
