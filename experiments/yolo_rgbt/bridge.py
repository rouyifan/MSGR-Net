"""MSGC bridge for the six-channel YOLOv11-RGBT midfusion layouts."""
import torch
from torch import nn
from src.nn.backbone.msgc import ConvFusionBlock, ModalityScaleGraphController


class SelectScale(nn.Module):
    def __init__(self, index):
        super().__init__()
        self.index = index

    def forward(self, x):
        return x[self.index]


class ConcatP3(nn.Module):
    def forward(self, inputs):
        return torch.cat((inputs[0], inputs[1][0]), dim=1)


class ConcatResidualMSGR(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.base = nn.ModuleList(ConvFusionBlock(c, act="silu") for c in channels)
        self.graph = nn.ModuleList(ConvFusionBlock(c, act="silu") for c in channels)
        self.controller = ModalityScaleGraphController(channels=channels, hidden_dim=128, groups=16, rho_max=0.15, rho_init=0.02, num_layers=1, edge_dropout=0.1)

    def forward(self, features):
        rgb, ir = features[:3], features[3:]
        base = [m(r, t) for m, r, t in zip(self.base, rgb, ir)]
        refined = self.controller(rgb, ir, base, self.graph)
        return [torch.cat((r + (f - b), t + (f - b)), dim=1) for r, t, b, f in zip(rgb, ir, base, refined)]


def attach_msgr(model, family):
    if family == "v5s":
        channels, p3_concat_index = (128, 256, 512), 31
    elif family == "v11s":
        channels, p3_concat_index = (256, 256, 512), 30
    else:
        raise ValueError(f"Unsupported YOLO family {family}")
    sources = [6, 8, 10, 16, 18, 20]
    for index, module, source in ((21, ConcatResidualMSGR(channels), sources), (22, SelectScale(1), 21), (23, SelectScale(2), 21), (p3_concat_index, ConcatP3(), [-1, 21])):
        old = model.model[index]
        module.i, module.f = old.i, source
        module.type = type(module).__name__
        module.np = sum(p.numel() for p in module.parameters())
        model.model[index] = module
    model.save = sorted(set(model.save + sources + [21, 22, 23]))
    return model
