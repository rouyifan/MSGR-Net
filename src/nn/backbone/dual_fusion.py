"""Dual PResNet backbone with modality-scale graph calibration."""

import torch
import torch.nn as nn

from ...core import register
from .msgc import ConvFusionBlock, ModalityScaleGraphController
from .presnet import PResNet

__all__ = ["DualPResNetFusion"]


class ConvNeXtV2NanoAdapter(nn.Module):
    """ImageNet-pretrained ConvNeXt V2 Nano with three RT-DETR projections."""

    out_channels = [128, 256, 512]
    out_strides = [8, 16, 32]

    def __init__(self, pretrained_path=None):
        super().__init__()
        import timm
        options = {}
        if pretrained_path:
            options["pretrained_cfg_overlay"] = {"file": str(pretrained_path)}
        self.features = timm.create_model(
            "convnextv2_nano.fcmae_ft_in1k", pretrained=bool(pretrained_path),
            features_only=True, out_indices=(1, 2, 3), **options
        )
        channels = self.features.feature_info.channels()
        if channels != [160, 320, 640]:
            raise RuntimeError(f"Unexpected ConvNeXt V2 Nano channels: {channels}")
        self.projections = nn.ModuleList(
            nn.Conv2d(a, b, 1) for a, b in zip(channels, self.out_channels)
        )
        self.register_buffer("input_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("input_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.input_mean.to(dtype=x.dtype)) / self.input_std.to(dtype=x.dtype)
        return [p(f) for p, f in zip(self.projections, self.features(x))]


@register()
class DualPResNetFusion(nn.Module):
    """Run independent RGB/IR backbones and fuse P3-P5 features with MSGC."""

    def __init__(
        self,
        depth,
        variant="d",
        num_stages=4,
        return_idx=(1, 2, 3),
        act="relu",
        freeze_at=-1,
        freeze_norm=True,
        pretrained=False,
        fusion_type="msgc",
        msgc_hidden_dim=128,
        msgc_groups=16,
        msgc_rho_max=0.15,
        msgc_rho_init=0.02,
        msgc_layers=1,
        msgc_edge_dropout=0.1,
        msgc_freq_detach=True,
        msgc_node_stats="avg_max_freq_lh",
        msgc_freq_descriptor="fft",
        msgc_freq_mask_mode="hard",
        msgc_cross_scale_edges=False,
        msgc_relation_gate=False,
        msgc_freq_relation=False,
        msgc_hf_exchange_mode="none",
        graph_dropout=0.0,
        msgc_grc_mode="calibrated",
        msgc_topology="adjacent",
        msgc_relations=(True, True, True),
        msgc_graph_op="origin",
        msgc_graph_scales="p3p4p5",
        msgc_node_mode="compact",
        backbone_type="presnet",
        convnextv2_pretrained_path=None,
    ):
        super().__init__()
        self.fusion_type = str(fusion_type).lower()
        self.use_p2_context = msgc_graph_scales == "p2p3p4p5"
        if self.use_p2_context and (backbone_type != "presnet" or depth != 18 or self.fusion_type == "concat"):
            raise ValueError("Eight-node context requires MSGC with the ResNet-18 backbone.")
        if self.fusion_type not in {"concat", "msgc", "msgc_group", "msgc_scalar"}:
            raise ValueError("Unsupported fusion type.")
        final_settings = {
            "msgc_freq_descriptor": (msgc_freq_descriptor, "fft"),
            "msgc_freq_mask_mode": (msgc_freq_mask_mode, "hard"),
            "msgc_cross_scale_edges": (msgc_cross_scale_edges, False),
            "msgc_relation_gate": (msgc_relation_gate, False),
            "msgc_freq_relation": (msgc_freq_relation, False),
            "msgc_hf_exchange_mode": (msgc_hf_exchange_mode, "none"),
        }
        for name, (value, expected) in final_settings.items():
            if value != expected:
                raise ValueError(
                    f"The main-model release requires {name}={expected!r}, got {value!r}."
                )

        backbone_args = dict(
            depth=depth,
            variant=variant,
            num_stages=num_stages,
            return_idx=[0, 1, 2, 3] if self.use_p2_context else list(return_idx),
            act=act,
            freeze_at=freeze_at,
            freeze_norm=freeze_norm,
            pretrained=pretrained,
        )
        if backbone_type == "presnet":
            self.visible_backbone = PResNet(**backbone_args)
            self.infrared_backbone = PResNet(**backbone_args)
        elif backbone_type == "convnextv2_nano":
            self.visible_backbone = ConvNeXtV2NanoAdapter(convnextv2_pretrained_path)
            self.infrared_backbone = ConvNeXtV2NanoAdapter(convnextv2_pretrained_path)
        else:
            raise ValueError(f"Unsupported backbone: {backbone_type}")
        self.out_channels = self.visible_backbone.out_channels[1:] if self.use_p2_context else self.visible_backbone.out_channels
        self.out_strides = self.visible_backbone.out_strides[1:] if self.use_p2_context else self.visible_backbone.out_strides
        if len(self.out_channels) != 3:
            raise ValueError("MSGC requires return_idx to provide exactly P3, P4, and P5.")

        self.fusion_blocks = None if self.fusion_type != "concat" and msgc_grc_mode == "direct" else nn.ModuleList([
            ConvFusionBlock(channel, act=act) for channel in self.out_channels
        ])
        if self.fusion_type == "concat":
            self.graph_fusion_blocks = None
            self.fusion_controller = None
            return
        self.graph_fusion_blocks = nn.ModuleList([
            ConvFusionBlock(channel, act=act) for channel in self.out_channels
        ])
        self.fusion_controller = ModalityScaleGraphController(
            channels=self.out_channels,
            hidden_dim=msgc_hidden_dim,
            groups=msgc_groups,
            rho_max=msgc_rho_max,
            rho_init=msgc_rho_init,
            num_layers=msgc_layers,
            dropout=graph_dropout,
            edge_dropout=msgc_edge_dropout,
            freq_detach=msgc_freq_detach,
            act=act,
            node_stats=msgc_node_stats,
            grc_mode=msgc_grc_mode,
            topology=msgc_topology,
            relations=msgc_relations,
            graph_op=msgc_graph_op,
            graph_scales=msgc_graph_scales,
            node_mode=msgc_node_mode,
        )

    @staticmethod
    def _split_inputs(inputs):
        if isinstance(inputs, dict):
            if "visible" not in inputs or "infrared" not in inputs:
                raise KeyError("Dual input dictionaries require 'visible' and 'infrared'.")
            return inputs["visible"], inputs["infrared"]
        if isinstance(inputs, (tuple, list)) and len(inputs) == 2:
            return inputs[0], inputs[1]
        if torch.is_tensor(inputs) and inputs.ndim == 4 and inputs.shape[1] == 6:
            return inputs[:, :3], inputs[:, 3:]
        raise TypeError("Expected paired tensors, a visible/infrared dict, or a six-channel tensor.")

    def forward(self, inputs):
        visible, infrared = self._split_inputs(inputs)
        visible_features = self.visible_backbone(visible)
        infrared_features = self.infrared_backbone(infrared)
        p2_features = None
        if self.use_p2_context:
            p2_features = (visible_features[0], infrared_features[0])
            visible_features, infrared_features = visible_features[1:], infrared_features[1:]
        base_features = None if self.fusion_blocks is None else [
            fusion(visible_feature, infrared_feature)
            for fusion, visible_feature, infrared_feature in zip(
                self.fusion_blocks, visible_features, infrared_features
            )
        ]
        if self.fusion_controller is None:
            return base_features
        return self.fusion_controller(
            visible_features,
            infrared_features,
            base_features,
            self.graph_fusion_blocks,
            p2_features=p2_features,
        )
