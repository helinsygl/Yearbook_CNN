# Own CNN: compact three-stage residual regressor with a depthwise-separable block.

import copy
import os

import torch
import torch.nn as nn
from thop import profile


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, stride=1, groups=1):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    @property
    def conv(self):
        return self[0]

    @property
    def bn(self):
        return self[1]


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = ConvBNReLU(in_channels, out_channels, stride=stride)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels and stride == 1
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.activation(self.conv2(self.conv1(x)) + self.shortcut(x))


class DepthwiseSeparableResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.depthwise = ConvBNReLU(channels, channels, groups=channels)
        self.pointwise = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.activation(self.pointwise(self.depthwise(x)) + x)


class YearbookCNN(nn.Module):
    """Small from-scratch CNN; residual stages preserve detail as resolution decreases."""

    def __init__(self):
        super().__init__()
        self.stem = ConvBNReLU(1, 24)
        self.stage1 = ResidualBlock(24, 24)
        self.stage2 = ResidualBlock(24, 48, stride=2)
        self.stage3 = ResidualBlock(48, 64, stride=2)
        self.efficient_block = DepthwiseSeparableResidualBlock(64)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=0.2)
        self.regressor = nn.Linear(64, 1)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.efficient_block(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return self.regressor(x).squeeze(-1)


def _out_hw(height, width, kernel, stride, padding):
    return (
        (height + 2 * padding - kernel) // stride + 1,
        (width + 2 * padding - kernel) // stride + 1,
    )


def layer_table(model, img_size):
    """Calculate layer shapes, trainable parameters, receptive fields and Conv/Linear MACs."""
    rows = []
    height = width = img_size
    channels = 1
    receptive_field = 1
    jump = 1
    total_params = 0
    total_macs = 0

    def add_conv(name, conv):
        nonlocal height, width, channels, receptive_field, jump
        nonlocal total_params, total_macs
        kernel = conv.kernel_size[0]
        stride = conv.stride[0]
        padding = conv.padding[0]
        height, width = _out_hw(height, width, kernel, stride, padding)
        channels = conv.out_channels
        weights = conv.weight.numel()
        params = weights + (conv.bias.numel() if conv.bias is not None else 0)
        macs = weights * height * width
        receptive_field += (kernel - 1) * jump
        jump *= stride
        total_params += params
        total_macs += macs
        rows.append((name, (1, channels, height, width), params, receptive_field, macs))

    def add_batch_norm(name, batch_norm):
        nonlocal total_params
        params = sum(p.numel() for p in batch_norm.parameters())
        total_params += params
        rows.append((name, (1, channels, height, width), params, receptive_field, 0))

    def add_conv_bn_relu(name, block):
        add_conv(name + ".conv", block.conv)
        add_batch_norm(name + ".bn", block.bn)
        rows.append((name + ".relu", (1, channels, height, width), 0, receptive_field, 0))

    def add_residual(name, block):
        nonlocal height, width, channels, receptive_field, jump
        input_shape = (height, width, channels)
        input_receptive_field, input_jump = receptive_field, jump

        add_conv_bn_relu(name + ".conv1", block.conv1)
        add_conv(name + ".conv2", block.conv2[0])
        add_batch_norm(name + ".bn2", block.conv2[1])
        main_shape = (height, width, channels)
        main_receptive_field, main_jump = receptive_field, jump

        if isinstance(block.shortcut, nn.Identity):
            skip_shape = input_shape
            skip_receptive_field, skip_jump = input_receptive_field, input_jump
        else:
            shortcut_conv = block.shortcut[0]
            stride = shortcut_conv.stride[0]
            skip_height, skip_width = _out_hw(
                input_shape[0],
                input_shape[1],
                shortcut_conv.kernel_size[0],
                stride,
                shortcut_conv.padding[0],
            )
            skip_shape = (skip_height, skip_width, shortcut_conv.out_channels)
            skip_jump = input_jump * stride
            skip_receptive_field = input_receptive_field
            weights = shortcut_conv.weight.numel()
            params = weights + sum(p.numel() for p in block.shortcut[1].parameters())
            macs = weights * skip_height * skip_width
            total_params_local = params
            rows.append(
                (
                    name + ".shortcut",
                    (1, skip_shape[2], skip_shape[0], skip_shape[1]),
                    total_params_local,
                    skip_receptive_field,
                    macs,
                )
            )
            total_params_nonlocal[0] += params
            total_macs_nonlocal[0] += macs

        if main_shape != skip_shape or main_jump != skip_jump:
            raise RuntimeError("%s residual branches have incompatible shapes" % name)
        height, width, channels = main_shape
        receptive_field = max(main_receptive_field, skip_receptive_field)
        jump = main_jump
        rows.append(
            (name + ".add_relu", (1, channels, height, width), 0, receptive_field, 0)
        )

    total_params_nonlocal = [0]
    total_macs_nonlocal = [0]

    add_conv_bn_relu("stem", model.stem)
    add_residual("stage1", model.stage1)
    add_residual("stage2", model.stage2)
    add_residual("stage3", model.stage3)
    add_conv_bn_relu("efficient_block.depthwise", model.efficient_block.depthwise)
    add_conv("efficient_block.pointwise.conv", model.efficient_block.pointwise[0])
    add_batch_norm("efficient_block.pointwise.bn", model.efficient_block.pointwise[1])
    rows.append(
        (
            "efficient_block.add_relu",
            (1, channels, height, width),
            0,
            receptive_field,
            0,
        )
    )
    total_params += total_params_nonlocal[0]
    total_macs += total_macs_nonlocal[0]

    pool_rf = receptive_field + (height - 1) * jump
    rows.append(("global_average_pool", (1, channels, 1, 1), 0, pool_rf, 0))
    head_params = sum(p.numel() for p in model.regressor.parameters())
    head_macs = model.regressor.in_features * model.regressor.out_features
    total_params += head_params
    total_macs += head_macs
    rows.append(("regressor", (1, 1), head_params, pool_rf, head_macs))

    numel = sum(p.numel() for p in model.parameters())
    if total_params != numel:
        raise RuntimeError("layer table params %d != model params %d" % (total_params, numel))

    table = __import__("pandas").DataFrame(
        rows,
        columns=[
            "layer",
            "out_shape",
            "params",
            "receptive_field",
            "Conv/Linear MACs",
        ],
    )
    table.to_csv(
        os.path.join(REPORT_DIR, "own_cnn_v2_%d_layer_table.csv" % img_size),
        index=False,
    )
    print(table.to_string(index=False))
    print("total params: %d" % numel)
    print("conv/linear MACs per image: %d (%.3f MFLOPs)" % (total_macs, 2 * total_macs / 1e6))

    with torch.no_grad():
        output = model(torch.zeros(1, 1, img_size, img_size))
    if output.shape != (1,):
        raise RuntimeError("unexpected model output shape: %s" % (tuple(output.shape),))

    probe = copy.deepcopy(model).eval()
    thop_macs, thop_params = profile(
        probe, inputs=(torch.zeros(1, 1, img_size, img_size),), verbose=False
    )
    if int(thop_params) != numel:
        raise RuntimeError("thop param count disagrees with model parameters")
    print(
        "THOP MACs per image: %d (includes additional supported non-Conv/Linear ops)"
        % int(thop_macs)
    )
    return {
        "params": int(numel),
        "macs": int(total_macs),
        "thop_macs": int(thop_macs),
        "mflops": 2 * total_macs / 1e6,
        "img_size": img_size,
    }


if __name__ == "__main__":
    def _complexity():
        set_seed(SEED)
        return layer_table(YearbookCNN(), IMG_SIZE)

    complexity_info = run_tracked("own_cnn_v2_64_layer_table", _complexity)
    print(complexity_info)

    ablation_complexity_info = run_tracked(
        "own_cnn_v2_96_layer_table",
        lambda: layer_table(YearbookCNN(), ABLATION_IMG_SIZE),
    )
    print(ablation_complexity_info)
