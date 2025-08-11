import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

def get_model():
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)

    for param in model.parameters():
        param.requires_grad = False

    model.fc = nn.Linear(model.fc.in_features, 10)

    return model
