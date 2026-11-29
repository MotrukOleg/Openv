import torch
import torch.nn as nn
from torchvision.models import AlexNet_Weights, GoogLeNet_Weights, alexnet, googlenet

from defpool import DefPool2d

CROP_SIZE = 227


class AlexNetBackbone(nn.Module):
    vector_dim = 4096

    def __init__(self, pretrained):
        super().__init__()
        base = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1 if pretrained else None)
        self.conv1_5 = base.features[:12]
        self.head = nn.Sequential(base.features[12], nn.Flatten(), *base.classifier[:6])

    def features(self, x):
        return self.conv1_5(x)

    def vector(self, f):
        return self.head(f)

    def fine_tune_parameters(self):
        return list(self.conv1_5[6:].parameters()) + list(self.head.parameters())


class GoogLeNetBackbone(nn.Module):
    vector_dim = 1024

    def __init__(self, pretrained):
        super().__init__()
        if pretrained:
            base = googlenet(weights=GoogLeNet_Weights.IMAGENET1K_V1)
        else:
            base = googlenet(weights=None, init_weights=False)
        self.transform_input = base.transform_input
        self.early = nn.Sequential(base.conv1, base.maxpool1, base.conv2, base.conv3, base.maxpool2,
                                   base.inception3a, base.inception3b, base.maxpool3, base.inception4a,
                                   base.inception4b, base.inception4c, base.inception4d)
        self.late = nn.Sequential(base.inception4e, base.maxpool4, base.inception5a, base.inception5b)
        self.head = nn.Sequential(base.avgpool, nn.Flatten(), base.dropout)

    def _transform(self, x):
        if not self.transform_input:
            return x
        r = x[:, 0:1] * (0.229 / 0.5) + (0.485 - 0.5) / 0.5
        g = x[:, 1:2] * (0.224 / 0.5) + (0.456 - 0.5) / 0.5
        b = x[:, 2:3] * (0.225 / 0.5) + (0.406 - 0.5) / 0.5
        return torch.cat([r, g, b], dim=1)

    def features(self, x):
        return self.late(self.early(self._transform(x)))

    def vector(self, f):
        return self.head(f)

    def fine_tune_parameters(self):
        return [p for m in self.late.modules() if not isinstance(m, nn.BatchNorm2d)
                for p in m.parameters(recurse=False)]


BACKBONES = {"alexnet": AlexNetBackbone, "googlenet": GoogLeNetBackbone}


class PartFilters(nn.Module):
    def __init__(self, in_channels, sizes=(3, 5, 7), per_size=32):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv2d(in_channels, per_size, s, padding=s // 2) for s in sizes)
        for conv in self.convs:
            nn.init.normal_(conv.weight, std=0.01)
            nn.init.zeros_(conv.bias)

    def forward(self, f):
        return torch.relu(torch.cat([conv(f) for conv in self.convs], dim=1))


class DeepIDNet(nn.Module):
    def __init__(self, num_classes, backbone="alexnet", use_def=True, learn_penalty=True, R=2, stride=2,
                 part_sizes=(3, 5, 7), per_size=32, pretrained=True, loss="softmax"):
        super().__init__()
        self.backbone = BACKBONES[backbone](pretrained)
        self.num_classes = num_classes
        self.use_def = use_def
        self.loss = loss

        z_dim = self.backbone.vector_dim
        if use_def:
            self.backbone.eval()
            with torch.no_grad():
                channels, height = self.backbone.features(torch.zeros(1, 3, CROP_SIZE, CROP_SIZE)).shape[1:3]
            parts = len(part_sizes) * per_size
            out_size = (height - 1) // stride + 1
            self.part_conv = PartFilters(channels, part_sizes, per_size)
            self.def_pool = DefPool2d(parts, R, stride, learn_penalty)
            self.conv7 = nn.Sequential(nn.Conv2d(parts, parts, 3, padding=1, groups=len(part_sizes)), nn.ReLU(),
                                       nn.Flatten())
            z_dim += parts * out_size ** 2

        self.cls_head = nn.Linear(z_dim, num_classes + 1)
        self.reg_head = nn.Linear(z_dim, 4 * num_classes)
        nn.init.normal_(self.cls_head.weight, std=0.01)
        nn.init.normal_(self.reg_head.weight, std=0.001)
        nn.init.zeros_(self.cls_head.bias)
        nn.init.zeros_(self.reg_head.bias)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        for m in self.backbone.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, crops):
        f = self.backbone.features(crops)
        z = self.backbone.vector(f)
        if self.use_def:
            z = torch.cat([z, self.conv7(self.def_pool(self.part_conv(f)))], dim=1)
        return self.cls_head(z), self.reg_head(z)

    def class_probs(self, logits):
        if self.loss == "hinge":
            logits = torch.cat([torch.zeros_like(logits[:, :1]), logits[:, 1:]], dim=1)
        return torch.softmax(logits, dim=1)

    @torch.no_grad()
    def part_shifts(self, crops):
        _, arg = self.def_pool(self.part_conv(self.backbone.features(crops)), return_arg=True)
        return arg

    def new_parameters(self):
        modules = [self.cls_head, self.reg_head]
        if self.use_def:
            modules += [self.part_conv, self.conv7]
        return [p for m in modules for p in m.parameters()]

    def fine_tune_parameters(self):
        return self.backbone.fine_tune_parameters()

    def set_stage(self, stage):
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        if stage == 2:
            for p in self.fine_tune_parameters():
                p.requires_grad_(True)
