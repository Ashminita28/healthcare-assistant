"""pretrained ResNet18 adapted to chest X-rays"""

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def build_resnet(pretrained=True):
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)


    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True


    model.fc = nn.Linear(model.fc.in_features, 2)
    return model
