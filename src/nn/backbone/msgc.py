"""Modality-scale graph calibration for paired RGB-infrared features."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import get_activation
from .presnet import ConvNormLayer

__all__ = ["ConvFusionBlock", "ModalityScaleGraphController"]


class ConvFusionBlock(nn.Module):
    """Project concatenated same-scale RGB/IR features to the original width."""

    def __init__(self, channels: int, act: str = "relu"):
        super().__init__()
        self.proj = ConvNormLayer(channels * 2, channels, 1, 1, act=act)

    def forward(self, visible: torch.Tensor, infrared: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([visible, infrared], dim=1))


class RelationAwareGraphLayer(nn.Module):
    """Single-head attention over self, adjacent-scale, and cross-modal relations."""

    def __init__(
        self,
        hidden_dim: int,
        dropout: float = 0.0,
        edge_dropout: float = 0.1,
        act: str = "relu",
        topology: str = "adjacent",
        relations=(True, True, True),
        graph_op: str = "origin",
    ):
        super().__init__()
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive.")
        if not 0.0 <= edge_dropout < 1.0:
            raise ValueError("edge_dropout must be in [0, 1).")

        self.hidden_dim = hidden_dim
        self.edge_dropout = edge_dropout
        if topology not in {"adjacent", "full"} or len(relations) != 3 or not any(relations):
            raise ValueError("Invalid graph topology or relation selection.")
        self.relations = tuple(relations)
        if graph_op not in {"origin", "rsm", "global_mlp", "mhsa", "gatv2", "rgcn"}:
            raise ValueError("Unsupported graph operator.")
        self.graph_op = graph_op
        self.q_proj = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(3)])
        self.k_proj = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(3)])
        self.v_proj = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(3)])
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            get_activation(act),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)
        if graph_op == "global_mlp":
            self.global_mlp = nn.Sequential(nn.Linear(6 * hidden_dim, 96), nn.ReLU(), nn.Linear(96, 6 * hidden_dim))
        if graph_op == "mhsa":
            self.attention = nn.MultiheadAttention(hidden_dim, 4, dropout=dropout, batch_first=True)
        if graph_op == "gatv2":
            self.left_proj = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(3)])
            self.right_proj = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(3)])
            self.attn = nn.Parameter(torch.empty(3, hidden_dim))
            self.rel_bias = nn.Parameter(torch.zeros(3))
            for module in (*self.left_proj, *self.right_proj):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
            nn.init.xavier_uniform_(self.attn)

        masks = torch.zeros(3, 6, 6, dtype=torch.bool)
        for node_index in range(6):
            masks[0, node_index, node_index] = True
        for first, second in ((0, 1), (1, 2), (3, 4), (4, 5)):
            masks[1, first, second] = True
            masks[1, second, first] = True
        for first, second in ((0, 3), (1, 4), (2, 5)):
            masks[2, first, second] = True
            masks[2, second, first] = True
        if topology == "full":
            for i in range(6):
                for j in range(6):
                    if i != j and i // 3 == j // 3:
                        masks[1, i, j] = True
                    if i // 3 != j // 3:
                        masks[2, i, j] = True
        self.register_buffer("edge_masks", masks, persistent=False)
        self._reset_parameters()
        if graph_op in {"rsm", "global_mlp", "mhsa", "gatv2", "rgcn"}:
            del self.q_proj, self.k_proj
        if graph_op in {"global_mlp", "mhsa"}:
            del self.v_proj
        if graph_op == "mhsa":
            del self.out_proj
            for name, parameter in self.attention.named_parameters():
                if "weight" in name:
                    nn.init.xavier_uniform_(parameter)
                elif "bias" in name:
                    nn.init.zeros_(parameter)

    def _reset_parameters(self):
        for projections in (self.q_proj, self.k_proj, self.v_proj):
            for projection in projections:
                nn.init.xavier_uniform_(projection.weight)
                nn.init.zeros_(projection.bias)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, nodes: torch.Tensor, node_indices=None, edge_masks=None) -> torch.Tensor:
        if self.graph_op == "global_mlp":
            if nodes.shape[1] != 6:
                raise ValueError("Global MLP requires six nodes.")
            messages = self.global_mlp(nodes.flatten(1)).view_as(nodes)
            nodes = self.norm1(nodes + self.dropout(self.out_proj(messages)))
            return self.norm2(nodes + self.dropout(self.ffn(nodes)))
        if self.graph_op == "mhsa":
            messages, _ = self.attention(nodes, nodes, nodes, need_weights=False)
            nodes = self.norm1(nodes + self.dropout(messages))
            return self.norm2(nodes + self.dropout(self.ffn(nodes)))
        messages = torch.zeros_like(nodes)
        scale = math.sqrt(self.hidden_dim)
        for relation_index in range(3):
            if not self.relations[relation_index]:
                continue
            value = self.v_proj[relation_index](nodes)
            mask = (self.edge_masks if edge_masks is None else edge_masks)[relation_index].to(device=nodes.device)
            if node_indices is not None:
                mask = mask.index_select(0, node_indices).index_select(1, node_indices)
            if self.graph_op in {"rsm", "rgcn"}:
                attention = mask.to(dtype=nodes.dtype)
                if self.graph_op == "rsm":
                    attention = attention / attention.sum(-1, keepdim=True).clamp_min(1)
                attention = attention.unsqueeze(0)
            else:
                if self.graph_op == "gatv2":
                    left = self.left_proj[relation_index](nodes)
                    right = self.right_proj[relation_index](nodes)
                    pair = F.leaky_relu(left.unsqueeze(2) + right.unsqueeze(1), negative_slope=0.2)
                    logits = torch.einsum("bijc,c->bij", pair, self.attn[relation_index]) / scale + self.rel_bias[relation_index]
                else:
                    query = self.q_proj[relation_index](nodes)
                    key = self.k_proj[relation_index](nodes)
                    logits = torch.matmul(query, key.transpose(-2, -1)) / scale
                logits = logits.masked_fill(~mask.unsqueeze(0), torch.finfo(logits.dtype).min)
                attention = F.softmax(logits.float(), dim=-1).to(dtype=nodes.dtype)
            if relation_index > 0 and self.edge_dropout > 0:
                attention = F.dropout(attention, p=self.edge_dropout, training=self.training)
            if self.graph_op == "rgcn":
                attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            messages = messages + torch.matmul(attention, value)

        nodes = self.norm1(nodes + self.dropout(self.out_proj(messages)))
        return self.norm2(nodes + self.dropout(self.ffn(nodes)))


class TensorRelationGraphLayer(nn.Module):
    """RGT over six aligned feature-map nodes; pool only after propagation."""

    def __init__(self, hidden_dim, dropout=0.0, edge_dropout=0.1, act="relu"):
        super().__init__()
        self.hidden_dim, self.edge_dropout = hidden_dim, edge_dropout
        self.q_proj = nn.ModuleList(nn.Conv2d(hidden_dim, hidden_dim, 1) for _ in range(3))
        self.k_proj = nn.ModuleList(nn.Conv2d(hidden_dim, hidden_dim, 1) for _ in range(3))
        self.v_proj = nn.ModuleList(nn.Conv2d(hidden_dim, hidden_dim, 1) for _ in range(3))
        self.rel_bias = nn.Parameter(torch.zeros(3))
        self.out_proj = nn.Conv2d(hidden_dim, hidden_dim, 1)
        self.norm1, self.norm2 = nn.LayerNorm(hidden_dim), nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(nn.Conv2d(hidden_dim, hidden_dim * 2, 1), get_activation(act), nn.Dropout(dropout), nn.Conv2d(hidden_dim * 2, hidden_dim, 1))
        self.dropout = nn.Dropout(dropout)
        masks = torch.zeros(3, 6, 6, dtype=torch.bool)
        masks[0].fill_diagonal_(True)
        for a, b in ((0, 1), (1, 2), (3, 4), (4, 5)):
            masks[1, a, b] = masks[1, b, a] = True
        for a, b in ((0, 3), (1, 4), (2, 5)):
            masks[2, a, b] = masks[2, b, a] = True
        self.register_buffer("edge_masks", masks, persistent=False)
        for module in (*self.q_proj, *self.k_proj, *self.v_proj, self.out_proj, self.ffn[0], self.ffn[3]):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

    @staticmethod
    def project(module, nodes):
        b, n, c, h, w = nodes.shape
        return module(nodes.reshape(b * n, c, h, w)).reshape(b, n, -1, h, w)

    @staticmethod
    def normalize(norm, nodes):
        return norm(nodes.permute(0, 1, 3, 4, 2)).permute(0, 1, 4, 2, 3).contiguous()

    def forward(self, nodes):
        messages = torch.zeros_like(nodes)
        scale = math.sqrt(self.hidden_dim) * nodes.shape[-2] * nodes.shape[-1]
        for index in range(3):
            q = self.project(self.q_proj[index], nodes).flatten(2)
            k = self.project(self.k_proj[index], nodes).flatten(2)
            value = self.project(self.v_proj[index], nodes)
            logits = q @ k.transpose(-1, -2) / scale + self.rel_bias[index]
            logits = logits.masked_fill(~self.edge_masks[index].unsqueeze(0), torch.finfo(logits.dtype).min)
            attention = F.softmax(logits.float(), dim=-1).to(nodes.dtype)
            if index > 0 and self.edge_dropout:
                attention = F.dropout(attention, p=self.edge_dropout, training=self.training)
            messages = messages + torch.einsum("bij,bjchw->bichw", attention, value)
        nodes = self.normalize(self.norm1, nodes + self.dropout(self.project(self.out_proj, messages)))
        return self.normalize(self.norm2, nodes + self.dropout(self.project(self.ffn, nodes)))


class ModalityScaleGraphController(nn.Module):
    """Build six modality-scale nodes and calibrate three base fusion features."""

    def __init__(
        self,
        channels,
        hidden_dim: int = 128,
        groups: int = 16,
        rho_max: float = 0.15,
        rho_init: float = 0.02,
        num_layers: int = 1,
        dropout: float = 0.0,
        edge_dropout: float = 0.1,
        freq_detach: bool = True,
        act: str = "relu",
        node_stats: str = "avg_max_freq_lh",
        grc_mode: str = "calibrated",
        topology: str = "adjacent",
        relations=(True, True, True),
        graph_op: str = "origin",
        graph_scales: str = "p3p4p5",
        p2_channels: int = 64,
        node_mode: str = "compact",
    ):
        super().__init__()
        if len(channels) != 3:
            raise ValueError("MSGC expects exactly three feature scales.")
        if not 0.0 < rho_init < rho_max:
            raise ValueError("rho_init must be in (0, rho_max).")
        for channel in channels:
            if channel % groups != 0:
                raise ValueError("Every feature width must be divisible by groups.")

        self.channels = list(channels)
        self.hidden_dim = hidden_dim
        self.groups = groups
        self.rho_max = rho_max
        self.rho_init = rho_init
        self.freq_detach = freq_detach
        if node_mode not in {"compact", "dense_tensor"}:
            raise ValueError("Unsupported node mode.")
        if node_mode == "dense_tensor" and (graph_op != "origin" or graph_scales != "p3p4p5"):
            raise ValueError("Dense tensor nodes require the six-node original RGT.")
        self.node_mode = node_mode
        stat_options = {"avg_max": (), "avg_max_freq_l": ("low",),
                        "avg_max_freq_h": ("high",), "avg_max_freq_lh": ("low", "high")}
        if node_stats not in stat_options or grc_mode not in {"calibrated", "direct"}:
            raise ValueError("Invalid node statistics or calibration mode.")
        self.frequency_stats = stat_options[node_stats]
        self.grc_mode = grc_mode
        if graph_scales not in {"p3p4", "p4p5", "p3p4p5", "p2p3p4p5"}:
            raise ValueError("Unsupported graph scales.")
        if graph_op in {"global_mlp", "mhsa"} and graph_scales != "p3p4p5":
            raise ValueError("Selected graph operator requires the full six-node graph.")
        self.graph_scales = graph_scales
        if graph_scales == "p2p3p4p5":
            if node_stats != "avg_max_freq_lh" or graph_op != "origin":
                raise ValueError("Eight-node configuration uses full descriptors and RGT.")
            self.p2_node_proj = nn.Sequential(nn.Linear(p2_channels * 4, hidden_dim), get_activation(act), nn.Linear(hidden_dim, hidden_dim))
            self.p2_scale_embed = nn.Parameter(torch.zeros(hidden_dim))
        else:
            self.p2_node_proj = None

        # Each node concatenates GAP, GMP, low-frequency ratio, and high-frequency ratio.
        self.node_proj = nn.ModuleList([
            nn.Sequential(
                nn.Linear(channel * (2 + len(self.frequency_stats)), hidden_dim),
                get_activation(act),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for channel in channels
        ]) if node_mode == "compact" else None
        self.dense_node_proj = nn.ModuleList(nn.Conv2d(channel, hidden_dim, 1) for channel in channels) if node_mode == "dense_tensor" else None
        self.modality_embed = nn.Parameter(torch.empty(2, hidden_dim))
        self.scale_embed = nn.Parameter(torch.empty(3, hidden_dim))
        self.gnn_layers = nn.ModuleList([
            (TensorRelationGraphLayer(hidden_dim, dropout=dropout, edge_dropout=edge_dropout, act=act) if node_mode == "dense_tensor" else RelationAwareGraphLayer(
                hidden_dim,
                dropout=dropout,
                edge_dropout=edge_dropout,
                act=act,
                topology=topology,
                relations=relations,
                graph_op=graph_op,
            ))
            for _ in range(num_layers)
        ])

        relation_dim = hidden_dim * 4
        self.weight_mlp = nn.Sequential(
            nn.Linear(relation_dim, hidden_dim),
            get_activation(act),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2 * groups),
        )
        self.rho_mlp = nn.Sequential(
            nn.Linear(relation_dim, hidden_dim),
            get_activation(act),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        ) if grc_mode == "calibrated" else None
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.normal_(self.modality_embed, std=0.02)
        nn.init.normal_(self.scale_embed, std=0.02)
        for module in self.node_proj.modules() if self.node_proj is not None else ():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.zeros_(self.weight_mlp[-1].weight)
        nn.init.zeros_(self.weight_mlp[-1].bias)
        rho_ratio = self.rho_init / self.rho_max
        rho_bias = math.log(rho_ratio / (1.0 - rho_ratio))
        if self.rho_mlp is not None:
            nn.init.zeros_(self.rho_mlp[-1].weight)
            nn.init.constant_(self.rho_mlp[-1].bias, rho_bias)

    def _frequency_ratios(self, feature: torch.Tensor, eps: float = 1e-6):
        source = feature.detach() if self.freq_detach else feature

        def compute():
            spectrum = torch.fft.rfft2(source.float(), norm="ortho")
            magnitude = torch.log1p(spectrum.abs())
            height, frequency_width = magnitude.shape[-2:]
            width = feature.shape[-1]
            fy = torch.fft.fftfreq(height, device=feature.device).abs()
            fx = torch.fft.rfftfreq(width, device=feature.device).abs()
            fy = fy / fy.max().clamp_min(eps)
            fx = fx / fx.max().clamp_min(eps)
            radius = torch.sqrt(fy[:, None].square() + fx[None, :].square()) / math.sqrt(2.0)
            masks = (
                radius <= 0.33,
                (radius > 0.33) & (radius <= 0.66),
                radius > 0.66,
            )
            energies = []
            for mask in masks:
                mask = mask.to(dtype=magnitude.dtype).view(1, 1, height, frequency_width)
                energies.append((magnitude * mask).sum((2, 3)) / mask.sum().clamp_min(eps))
            total = energies[0] + energies[1] + energies[2] + eps
            return (
                (energies[0] / total).to(dtype=feature.dtype),
                (energies[2] / total).to(dtype=feature.dtype),
            )

        if self.freq_detach:
            with torch.no_grad():
                return compute()
        return compute()

    def _build_node(self, feature: torch.Tensor, modality_index: int, scale_index: int):
        stats = [
            F.adaptive_avg_pool2d(feature, 1).flatten(1),
            F.adaptive_max_pool2d(feature, 1).flatten(1),
        ]
        if self.frequency_stats:
            low, high = self._frequency_ratios(feature)
            frequencies = {"low": low, "high": high}
            stats.extend(frequencies[name] for name in self.frequency_stats)
        descriptor = torch.cat(stats, dim=1)
        node = self.node_proj[scale_index](descriptor)
        node = node + self.modality_embed[modality_index].view(1, -1)
        return node + self.scale_embed[scale_index].view(1, -1)

    def _expand_group_weight(self, group_weight: torch.Tensor, channels: int):
        return group_weight.repeat_interleave(channels // self.groups, dim=1).unsqueeze(-1).unsqueeze(-1)

    def forward(
        self,
        visible_features,
        infrared_features,
        base_features,
        graph_fusion_blocks: nn.ModuleList,
        p2_features=None,
    ):
        if not all(len(features) == 3 for features in (
            visible_features,
            infrared_features,
            graph_fusion_blocks,
        )):
            raise ValueError("MSGC expects three RGB, IR, base, and graph-fusion features.")
        if self.grc_mode == "calibrated" and (base_features is None or len(base_features) != 3):
            raise ValueError("Calibrated fusion requires three base features.")
        if base_features is None:
            base_features = [None] * 3

        if self.node_mode == "dense_tensor":
            target = visible_features[1].shape[-2:]
            maps = []
            for modality, features in enumerate((visible_features, infrared_features)):
                for index, feature in enumerate(features):
                    node = self.dense_node_proj[index](feature)
                    if node.shape[-2:] != target:
                        if node.shape[-2] >= target[0] and node.shape[-1] >= target[1]:
                            node = F.adaptive_avg_pool2d(node, target)
                        else:
                            node = F.interpolate(node, size=target, mode="bilinear", align_corners=False)
                    maps.append(node + self.modality_embed[modality].view(1, -1, 1, 1) + self.scale_embed[index].view(1, -1, 1, 1))
            tensor_nodes = torch.stack(maps, dim=1)
            for layer in self.gnn_layers:
                tensor_nodes = layer(tensor_nodes)
            nodes = tensor_nodes.mean(dim=(-2, -1))
        else:
            nodes = [
            self._build_node(feature, 0, scale_index)
            for scale_index, feature in enumerate(visible_features)
            ]
            nodes.extend(
            self._build_node(feature, 1, scale_index)
            for scale_index, feature in enumerate(infrared_features)
            )
            nodes = torch.stack(nodes, dim=1)
        if self.node_mode == "dense_tensor":
            pass
        elif self.graph_scales == "p2p3p4p5":
            if p2_features is None or len(p2_features) != 2:
                raise ValueError("Eight-node graph requires RGB and IR P2 features.")
            p2_nodes = []
            for modality_index, feature in enumerate(p2_features):
                low, high = self._frequency_ratios(feature)
                descriptor = torch.cat([feature.mean((2, 3)), feature.amax((2, 3)), low, high], dim=1)
                p2_nodes.append(self.p2_node_proj(descriptor) + self.modality_embed[modality_index] + self.p2_scale_embed)
            expanded = torch.cat((p2_nodes[0][:, None], nodes[:, :3], p2_nodes[1][:, None], nodes[:, 3:]), dim=1)
            masks = torch.zeros(3, 8, 8, dtype=torch.bool, device=nodes.device)
            masks[0].fill_diagonal_(True)
            for modality in range(2):
                for scale in range(3):
                    i = modality * 4 + scale
                    masks[1, i, i + 1] = masks[1, i + 1, i] = True
            for scale in range(4):
                masks[2, scale, scale + 4] = masks[2, scale + 4, scale] = True
            for layer in self.gnn_layers:
                expanded = layer(expanded, edge_masks=masks)
            nodes = torch.cat((expanded[:, 1:4], expanded[:, 5:8]), dim=1)
        elif self.graph_scales == "p3p4p5":
            for layer in self.gnn_layers:
                nodes = layer(nodes)
        else:
            indices = torch.tensor([0, 1, 3, 4] if self.graph_scales == "p3p4" else [1, 2, 4, 5], device=nodes.device)
            selected = nodes.index_select(1, indices)
            for layer in self.gnn_layers:
                selected = layer(selected, node_indices=indices)
            nodes = nodes.index_copy(1, indices, selected)

        outputs = []
        for scale_index, (visible, infrared, base, graph_fusion) in enumerate(zip(
            visible_features,
            infrared_features,
            base_features,
            graph_fusion_blocks,
        )):
            rgb_node = nodes[:, scale_index]
            ir_node = nodes[:, scale_index + 3]
            relation = torch.cat([
                rgb_node,
                ir_node,
                rgb_node - ir_node,
                rgb_node * ir_node,
            ], dim=1)
            weights = self.weight_mlp(relation).view(-1, 2, self.groups)
            weights = F.softmax(weights, dim=1)
            rgb_weight = self._expand_group_weight(weights[:, 0], visible.shape[1])
            ir_weight = self._expand_group_weight(weights[:, 1], infrared.shape[1])
            graph_feature = graph_fusion(visible * rgb_weight, infrared * ir_weight)
            if self.grc_mode == "direct":
                outputs.append(graph_feature)
            else:
                rho = self.rho_max * torch.sigmoid(self.rho_mlp(relation))
                rho = rho.view(-1, 1, 1, 1).to(dtype=base.dtype)
                outputs.append(base + rho * (graph_feature - base))
        return outputs
