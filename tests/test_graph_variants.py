"""Synthetic smoke tests; these do not replace training on paired data."""
import unittest
import torch
from src.nn.backbone.dual_fusion import DualPResNetFusion
from src.nn.backbone.msgc import ConvFusionBlock, ModalityScaleGraphController


class GraphVariantsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_operators_and_subgraphs(self):
        channels = [16, 32, 64]
        x = [torch.rand(2, c, size, size) for c, size in zip(channels, (8, 4, 2))]
        fusions = torch.nn.ModuleList(ConvFusionBlock(c) for c in channels)
        for op in ("origin", "rsm", "global_mlp", "mhsa", "gatv2", "rgcn"):
            for stats in ("avg_max", "avg_max_freq_l", "avg_max_freq_h", "avg_max_freq_lh"):
                controller = ModalityScaleGraphController(channels, hidden_dim=16, groups=4, graph_op=op, node_stats=stats, grc_mode="direct")
                result = controller(x, x, None, fusions)
                sum(y.mean() for y in result).backward()
                self.assertTrue(all(torch.isfinite(y).all() for y in result))
        for scale in ("p3p4", "p4p5"):
            controller = ModalityScaleGraphController(channels, hidden_dim=16, groups=4, graph_scales=scale, grc_mode="direct")
            self.assertEqual(len(controller(x, x, None, fusions)), 3)

    def test_direct_removes_unused_paths(self):
        model = DualPResNetFusion(depth=18, pretrained=False, msgc_grc_mode="direct")
        self.assertIsNone(model.fusion_blocks)
        self.assertIsNone(model.fusion_controller.rho_mlp)

    def test_dense_nodes_with_and_without_grc(self):
        channels = [16, 32, 64]
        x = [torch.rand(2, c, size, size) for c, size in zip(channels, (8, 4, 2))]
        fusions = torch.nn.ModuleList(ConvFusionBlock(c) for c in channels)
        for mode in ("direct", "calibrated"):
            controller = ModalityScaleGraphController(channels, hidden_dim=16, groups=4, node_mode="dense_tensor", grc_mode=mode)
            outputs = controller(x, x, None if mode == "direct" else x, fusions)
            sum(y.mean() for y in outputs).backward()
            self.assertTrue(all(torch.isfinite(y).all() for y in outputs))

    def test_eight_nodes_preserve_output_scales(self):
        model = DualPResNetFusion(depth=18, pretrained=False, msgc_graph_scales="p2p3p4p5").eval()
        with torch.no_grad():
            outputs = model(torch.rand(1, 6, 64, 64))
        self.assertEqual([tuple(x.shape[1:]) for x in outputs], [(128, 8, 8), (256, 4, 4), (512, 2, 2)])


if __name__ == "__main__":
    unittest.main()
