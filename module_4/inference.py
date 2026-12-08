"""create new synthetic chest X-rays with the trained cGAN."""

from pathlib import Path

import torch

from module_4.model import NOISE_SIZE, Generator

SAVED = Path(__file__).parent / "saved"


def load_model():
    model = Generator()
    model.load_state_dict(torch.load(SAVED / "xray_cgan.pt"))
    model.eval()
    return model


def generate_xrays(count, label, model):
    """Create X-rays of one class (0 = normal, 1 = pneumonia)."""
    noise = torch.randn(count, NOISE_SIZE)
    labels = torch.full((count,), label)
    with torch.no_grad():
        images = model(noise, labels)
    return ((images[:, 0] + 1) * 127.5).round().to(torch.uint8).numpy()
