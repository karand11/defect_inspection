import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


def get_model(num_classes=2):
    # Load pretrained ResNet18 using new weights syntax
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

    # Freeze all layers
    for param in model.parameters():
        param.requires_grad = False

    # Replace final layer
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes)
    )

    return model


def unfreeze_model(model):
    """Call this after initial training to fine-tune all layers."""
    for param in model.parameters():
        param.requires_grad = True
    return model