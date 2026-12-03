# Fine-tune the standard architectures with the same split and evaluation code.

import torch
import torch.nn as nn
from torchvision.models import resnet18, mobilenet_v3_small

try:
    from torchvision.models import ResNet18_Weights, MobileNet_V3_Small_Weights
    _RESNET_W = ResNet18_Weights.IMAGENET1K_V1
    _MOBILE_W = MobileNet_V3_Small_Weights.IMAGENET1K_V1
except ImportError:
    _RESNET_W = "pretrained"
    _MOBILE_W = "pretrained"

def _set_head_bias(head, train_mean):
    with torch.no_grad():
        head.bias.fill_(float(year_to_unit(train_mean)))


def _fine_tune_mode(model):
    model.train()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def build_resnet(pretrained, train_mean):
    if pretrained and _RESNET_W != "pretrained":
        model = resnet18(weights=_RESNET_W)
    elif pretrained:
        model = resnet18(pretrained=True)
    else:
        try:
            model = resnet18(weights=None)
        except TypeError:
            model = resnet18(pretrained=False)
    # Initialize the regression head at the training-label mean.
    set_seed(SEED)
    model.fc = nn.Linear(model.fc.in_features, 1)
    _set_head_bias(model.fc, train_mean)
    for parameter in model.parameters():
        parameter.requires_grad = True

    def train_mode():
        _fine_tune_mode(model)

    return model, train_mode

def build_mobilenet(pretrained, train_mean):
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
    _set_head_bias(model.classifier[-1], train_mean)
    for parameter in model.parameters():
        parameter.requires_grad = True

    def train_mode():
        _fine_tune_mode(model)

    return model, train_mode

if __name__ == "__main__":
    print("Pretraining carbon is historical and is NOT in emissions.csv. The runs below are the fine-tunes only.")
    train_mean = float(
        load_meta_and_images(IMG_SIZE)[0]
        .loc[lambda data: data.split == "train", "year"]
        .mean()
    )
    resnet, resnet_mode = build_resnet(pretrained=True, train_mean=train_mean)
    resnet_report = fit_or_load(
        resnet, "resnet18", IMG_SIZE, "imagenet", STD_EPOCHS, STD_LR,
        STD_PATIENCE, train_mode=resnet_mode,
    )
    mobile, mobile_mode = build_mobilenet(pretrained=True, train_mean=train_mean)
    mobile_report = fit_or_load(
        mobile, "mobilenet_v3_small", IMG_SIZE, "imagenet", STD_EPOCHS,
        STD_LR, STD_PATIENCE, train_mode=mobile_mode,
    )
    print("ResNet-18 test MAE", round(resnet_report["MAE"], 3))
    print("MobileNetV3-Small test MAE", round(mobile_report["MAE"], 3))
