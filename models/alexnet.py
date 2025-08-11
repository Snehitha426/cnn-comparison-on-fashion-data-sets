import torch.nn as nn
from torchvision.models import alexnet, AlexNet_Weights

def get_model():
    weights = AlexNet_Weights.DEFAULT
    model = alexnet(weights=weights)

    # Freeze all layers
    for param in model.parameters():
        param.requires_grad = False

    # Replace classifier head
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, 10)

    return model
