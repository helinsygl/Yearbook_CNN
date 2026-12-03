# Fine-tune the standard architectures with the same split and evaluation code.

import torch.nn as nn
from torchvision.models import resnet18, mobilenet_v3_small

try:
    from torchvision.models import ResNet18_Weights, MobileNet_V3_Small_Weights
    _RESNET_W = ResNet18_Weights.IMAGENET1K_V1
    _MOBILE_W = MobileNet_V3_Small_Weights.IMAGENET1K_V1
except ImportError:
    _RESNET_W = "pretrained"
    _MOBILE_W = "pretrained"

def build_resnet(pretrained):
    if pretrained and _RESNET_W != "pretrained":
        model = resnet18(weights=_RESNET_W)
    elif pretrained:
        model = resnet18(pretrained=True)
    else:
        try:
            model = resnet18(weights=None)
        except TypeError:
            model = resnet18(pretrained=False)
    # Seed only the new head. The body is either ImageNet weights or a checkpoint we load next.
    set_seed(SEED)
    model.fc = nn.Linear(model.fc.in_features, 1)
    for p in model.parameters():
        p.requires_grad = False
    # Last stage + head. Earlier filters stay at their ImageNet values: updating 11M weights on CPU
    # would dominate the project carbon, and the early filters already detect edges.
    for p in list(model.layer4.parameters()) + list(model.fc.parameters()):
        p.requires_grad = True

    def train_mode():
        model.eval()
        model.layer4.train()
        model.fc.train()

    return model, train_mode

def build_mobilenet(pretrained):
    if pretrained and _MOBILE_W != "pretrained":
        model = mobilenet_v3_small(weights=_MOBILE_W)
    elif pretrained:
        model = mobilenet_v3_small(pretrained=True)
    else:
        try:
            model = mobilenet_v3_small(weights=None)
        except TypeError:
            model = mobilenet_v3_small(pretrained=False)
    set_seed(SEED)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, 1)
    for p in model.parameters():
        p.requires_grad = False
    for p in list(model.features[-1].parameters()) + list(model.classifier.parameters()):
        p.requires_grad = True

    def train_mode():
        model.eval()
        model.features[-1].train()
        model.classifier.train()

    return model, train_mode

print("Pretraining carbon is historical and is NOT in emissions.csv. The runs below are the fine-tunes only.")
resnet, resnet_mode = build_resnet(pretrained=True)
resnet_report = fit_or_load(
    resnet, "resnet18", IMG_SIZE, "imagenet", STD_EPOCHS, STD_LR, STD_PATIENCE, train_mode=resnet_mode,
)
mobile, mobile_mode = build_mobilenet(pretrained=True)
mobile_report = fit_or_load(
    mobile, "mobilenet_v3_small", IMG_SIZE, "imagenet", STD_EPOCHS, STD_LR, STD_PATIENCE, train_mode=mobile_mode,
)
print("ResNet-18 test MAE", round(resnet_report["MAE"], 3))
print("MobileNetV3-Small test MAE", round(mobile_report["MAE"], 3))
