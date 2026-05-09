"""
Wide Residual Networks (WRN) for CIFAR-100.

Reference: "Wide Residual Networks" (Zagoruyko & Komodakis, BMVC 2016)
URL: https://arxiv.org/abs/1605.07146

WRN-d-k notation: depth=d, widen_factor=k
- WRN-40-2: depth=40, k=2
- WRN-16-2: depth=16, k=2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class WideBasic(nn.Module):
    def __init__(self, in_planes, planes, stride=1, dropout_rate=0.3):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)

        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)

        self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
            )

    def forward(self, x):
        out = self.dropout(self.conv1(F.relu(self.bn1(x))))
        out = self.conv2(F.relu(self.bn2(out)))
        out += self.shortcut(x)
        return out


class WideResNet(nn.Module):
    """Wide ResNet for CIFAR-100."""

    def __init__(self, depth, widen_factor, num_classes=100, dropout_rate=0.3):
        super().__init__()
        # depth = 6 * N + 4  =>  N = (depth - 4) / 6
        assert (depth - 4) % 6 == 0, f"depth should be 6n+4, got {depth}"
        n = (depth - 4) // 6
        k = widen_factor

        self.in_planes = 16
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)

        self.layer1 = self._make_layer(WideBasic, 16 * k, n, stride=1, dropout_rate=dropout_rate)
        self.layer2 = self._make_layer(WideBasic, 32 * k, n, stride=2, dropout_rate=dropout_rate)
        self.layer3 = self._make_layer(WideBasic, 64 * k, n, stride=2, dropout_rate=dropout_rate)

        self.bn_out = nn.BatchNorm2d(64 * k)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64 * k, num_classes)

        # Store feature maps for distillation
        self.features = {}
        self._register_hooks()

    def _make_layer(self, block, planes, blocks, stride, dropout_rate):
        layers = []
        for i in range(blocks):
            s = stride if i == 0 else 1
            layers.append(block(self.in_planes, planes, s, dropout_rate))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def _register_hooks(self):
        def hook_fn(name):
            def fn(_, __, output):
                self.features[name] = output

            return fn

        self.layer1.register_forward_hook(hook_fn("layer1"))
        self.layer2.register_forward_hook(hook_fn("layer2"))
        self.layer3.register_forward_hook(hook_fn("layer3"))

    def forward(self, x):
        out = self.conv1(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.relu(self.bn_out(out))
        out = self.avgpool(out)
        penultimate = out.view(out.size(0), -1)
        logits = self.fc(penultimate)
        return logits, penultimate


def wrn16_2_cifar(num_classes=100):
    return WideResNet(depth=16, widen_factor=2, num_classes=num_classes)


def wrn40_2_cifar(num_classes=100):
    return WideResNet(depth=40, widen_factor=2, num_classes=num_classes)


MODEL_REGISTRY = {
    "wrn16_2": wrn16_2_cifar,
    "wrn40_2": wrn40_2_cifar,
}
