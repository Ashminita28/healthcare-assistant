"""load the fine-tuned ResNet18 and classify one chest X-ray."""

from pathlib import Path

import torch
from torchvision import transforms

from module_2.inference import prepare_image
from module_6.model import build_resnet

SAVED = Path(__file__).parent / "saved"


transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_model():
    model = build_resnet(pretrained=False)
    model.load_state_dict(torch.load(SAVED / "resnet18.pt"))
    model.eval()
    return model


def predict_xray(image, model):
    """Returns the probability of each class:- normal, pneumonia."""
    x = transform(prepare_image(image)).unsqueeze(0)
    with torch.no_grad():
        return torch.softmax(model(x), dim=1)[0].tolist()
