"""load the trained CNN and classify one chest X-ray."""

from pathlib import Path

import torch
from PIL import ImageOps
from torchvision import transforms

from module_2.model import BasicCNN

SAVED = Path(__file__).parent / "saved"
CLASS_NAMES = ["Normal", "Pneumonia"]

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


def prepare_image(image):
    """Turn any uploaded image into a 28x28 grayscale image like Pneumoniamnist."""
    image = image.convert("L")
    side = min(image.size)
    return ImageOps.fit(image, (side, side)).resize((28, 28))


def load_model():
    model = BasicCNN()
    model.load_state_dict(torch.load(SAVED / "basic_cnn.pt"))
    model.eval()
    return model


def predict_xray(image, model):
    """Returns the probability of each class:-normal, pneumonia."""
    x = transform(prepare_image(image)).unsqueeze(0)
    with torch.no_grad():
        return torch.softmax(model(x), dim=1)[0].tolist()
