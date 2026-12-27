"""ResNet-18 for CIFAR and Tiny ImageNet, following He et al. (arXiv:1512.03385)."""

from functools import partial

from torch import nn
from torch.nn import functional as F

group_norm = partial(nn.GroupNorm, 2)


class BasicBlock(nn.Module):
    def __init__(self, in_planes, planes, stride, norm):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = norm(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = norm(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride=stride, bias=False), norm(planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResNet(nn.Module):
    def __init__(self, num_classes, l2_norm, norm):
        super().__init__()
        self.l2_norm = l2_norm
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        # Both original variants use group normalization in the stem.
        self.bn1 = group_norm(64)
        self.layer1 = self._layer(64, 64, 1, norm)
        self.layer2 = self._layer(64, 128, 2, norm)
        self.layer3 = self._layer(128, 256, 2, norm)
        self.layer4 = self._layer(256, 512, 2, norm)
        self.linear = nn.Linear(512, num_classes, bias=not l2_norm)

    @staticmethod
    def _layer(in_planes, planes, stride, norm):
        return nn.Sequential(BasicBlock(in_planes, planes, stride, norm), BasicBlock(planes, planes, 1, norm))

    def forward(self, x, return_feature=False):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, 1)
        out = out.view(out.size(0), -1)
        if self.l2_norm:
            self.linear.weight.data = F.normalize(self.linear.weight.data, p=2, dim=1)
            out = F.normalize(out, dim=1)
        logits = self.linear(out)
        return (out, logits) if return_feature else logits


def ResNet18(num_classes=10, l2_norm=False):
    return ResNet(num_classes, l2_norm, group_norm)


def ResNet18BN(num_classes=10, l2_norm=False):
    return ResNet(num_classes, l2_norm, nn.BatchNorm2d)
