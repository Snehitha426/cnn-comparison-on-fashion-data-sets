import torch.nn as nn
from torchvision.models import vgg16, VGG16_Weights

def get_model():
    weights = VGG16_Weights.DEFAULT
    model = vgg16(weights=weights)

    for param in model.parameters():
        param.requires_grad = False

    model.classifier[6] = nn.Linear(model.classifier[6].in_features, 10)

    return model
