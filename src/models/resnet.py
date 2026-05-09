"""
CIFAR-adapted ResNet for CIFAR-100 (32x32 images).

Modifications from ImageNet ResNet:
- Initial conv: 3x3 stride-1 (instead of 7x7 stride-2)
- No max-pool after initial conv
- First bottleneck block uses stride 1
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion * planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion * planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNetCIFAR(nn.Module):
    """ResNet adapted for CIFAR (32x32) images."""

    def __init__(self, block, num_blocks, num_classes=100):
        super().__init__()
        self.in_planes = 64

        # CIFAR adaptation: 3x3 conv stride-1, no max-pool
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # Store feature maps for distillation
        self.features = {}
        self._register_hooks()

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def _register_hooks(self):
        """Register forward hooks to capture intermediate features for AT/KD."""

        def hook_fn(name):
            def fn(_, __, output):
                self.features[name] = output

            return fn

        self.layer1.register_forward_hook(hook_fn("layer1"))
        self.layer2.register_forward_hook(hook_fn("layer2"))
        self.layer3.register_forward_hook(hook_fn("layer3"))
        self.layer4.register_forward_hook(hook_fn("layer4"))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        penultimate = out.view(out.size(0), -1)
        logits = self.fc(penultimate)
        return logits, penultimate


def resnet18_cifar(num_classes=100):
    return ResNetCIFAR(BasicBlock, [2, 2, 2, 2], num_classes)


def resnet34_cifar(num_classes=100):
    return ResNetCIFAR(BasicBlock, [3, 4, 6, 3], num_classes)


def resnet50_cifar(num_classes=100):
    return ResNetCIFAR(Bottleneck, [3, 4, 6, 3], num_classes)


def resnet101_cifar(num_classes=100):
    return ResNetCIFAR(Bottleneck, [3, 4, 23, 3], num_classes)


# Registry for config-driven instantiation
MODEL_REGISTRY = {
    "resnet18": resnet18_cifar,
    "resnet34": resnet34_cifar,
    "resnet50": resnet50_cifar,
    "resnet101": resnet101_cifar,
}
