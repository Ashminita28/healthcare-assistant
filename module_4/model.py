"""conditional GAN which creates synthetic chest X-rays."""

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm

NOISE_SIZE = 64
CLASSES = 2  


class Generator(nn.Module):
    """Turns random noise and a class label into a 28x28 X-ray."""

    def __init__(self):
        super().__init__()
        self.label_embedding = nn.Embedding(CLASSES, 16)
        self.network = nn.Sequential(
            nn.Linear(NOISE_SIZE + 16, 128 * 7 * 7),
            nn.Unflatten(1, (128, 7, 7)),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
            nn.Tanh(),  
        )

    def forward(self, noise, labels):
        return self.network(torch.cat([noise, self.label_embedding(labels)], dim=1))


class Discriminator(nn.Module):
    """Scores how real an X-ray looks for the given class label."""

    def __init__(self):
        super().__init__()
        self.label_embedding = nn.Embedding(CLASSES, 28 * 28)
        self.network = nn.Sequential(
            spectral_norm(nn.Conv2d(2, 32, kernel_size=4, stride=2, padding=1)),  # 14x14
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)),  # 7x7
            nn.LeakyReLU(0.2),
            nn.Flatten(),
            nn.Dropout(0.3),
            spectral_norm(nn.Linear(64 * 7 * 7, 1)),
        )

    def forward(self, images, labels):
        label_image = self.label_embedding(labels).view(-1, 1, 28, 28)
        return self.network(torch.cat([images, label_image], dim=1))
