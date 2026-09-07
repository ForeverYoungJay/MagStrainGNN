from pathlib import Path
import unittest

import numpy as np
import torch

from fcda_gat.config import DataConfig, ModelConfig
from fcda_gat.data import (
    collate_curves, collate_graph_curves, edge_feature_dim, fit_normalization, load_raw_graph, physics_node_dim,
    split_raw_graphs, transform_graph,
)
from fcda_gat.losses import curve_loss
from fcda_gat.model import FCDAGAT, OriginalCorrectedGCN, DeepSets
from fcda_gat.model import build_model


class PipelineSmokeTests(unittest.TestCase):
    def test_real_structure_forward_and_backward(self):
        path = Path(__file__).parents[1] / "data" / "structure-1"
        config = DataConfig(root=str(path.parent), crystal_symmetry="cubic-high-m-3m")
        raw = load_raw_graph(path, remove_dummy=True)
        self.assertEqual(raw.removed_nodes, 1)
        self.assertNotIn(1, raw.node_ids.tolist())
        stats = fit_normalization([raw], config)
        graph = transform_graph(raw, stats, config)
        batch = collate_curves([graph])
        model = FCDAGAT(
            node_dim=7,
            config=ModelConfig(hidden_dim=16, edge_dim=8, field_dim=8, heads=4, layers=2),
        )
        output = model(batch, return_attention=True)
        self.assertEqual(output.prediction.shape, graph.response.shape)
        self.assertEqual(output.grain_attention.shape, (graph.x.shape[0] * graph.field.numel(), 1))
        sums = torch.zeros(graph.field.numel(), 1).scatter_add_(0, batch.node_graph[:, None], output.grain_attention)
        torch.testing.assert_close(sums, torch.ones_like(sums), atol=1e-6, rtol=1e-6)
        self.assertEqual(len(output.local_attention), 2)
        loss, _ = curve_loss(output.prediction, batch.response, batch.curve_ptr, 0.05)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

        baseline_configs = [
            ModelConfig(hidden_dim=16, edge_dim=8, field_dim=8, heads=4, layers=2,
                        condition_local_on_field=False, condition_global_on_field=False),
            ModelConfig(hidden_dim=16, edge_dim=8, field_dim=8, heads=4, layers=2,
                        message_passing="gcn", use_edge_features=False,
                        condition_local_on_field=False, pooling="mean",
                        condition_global_on_field=False),
        ]
        for baseline_config in baseline_configs:
            baseline_output = FCDAGAT(7, baseline_config)(batch, return_attention=True)
            self.assertEqual(baseline_output.prediction.shape, graph.response.shape)

        structural_config = DataConfig(
            root=str(path.parent), crystal_symmetry="cubic-high-m-3m",
            topology_features="structural", node_physics_proxy=True,
            graph_physics_proxy=True,
            edge_orientation_features="symmetry_orbit",
        )
        structural_stats = fit_normalization([raw], structural_config)
        structural_graph = transform_graph(raw, structural_stats, structural_config)
        self.assertEqual(structural_graph.x.shape[1], physics_node_dim(structural_config))
        self.assertEqual(structural_graph.edge_attr.shape[1], edge_feature_dim(structural_config))
        self.assertEqual(structural_graph.graph_features.shape, (1,))
        structural_batch = collate_curves([structural_graph])
        structural_model = FCDAGAT(
            node_dim=physics_node_dim(structural_config),
            config=ModelConfig(
                hidden_dim=16, edge_dim=8, field_dim=8, heads=4, layers=2,
                edge_input_dim=edge_feature_dim(structural_config),
                pooling="volume_attention", use_virtual_node=True,
                graph_feature_dim=1,
            ),
        )
        structural_output = structural_model(structural_batch, return_attention=True)
        self.assertEqual(structural_output.prediction.shape, structural_graph.response.shape)
        structural_output.prediction.sum().backward()

        pgada_config = DataConfig(
            root=str(path.parent), crystal_symmetry="cubic-high-m-3m",
            node_physics_proxy=True, graph_physics_proxy=True,
        )
        pgada_stats = fit_normalization([raw], pgada_config)
        pgada_graph = transform_graph(raw, pgada_stats, pgada_config)
        pgada_batch = collate_curves([pgada_graph])
        pgada_model = FCDAGAT(
            node_dim=physics_node_dim(pgada_config),
            config=ModelConfig(
                hidden_dim=16, edge_dim=8, field_dim=8, heads=4, layers=2,
                graph_feature_dim=1,
                physics_guided_local_attention=True,
                residual_attention_prior=True,
                pooling="physics_query_attention",
            ),
        )
        pgada_output = pgada_model(pgada_batch, return_attention=True)
        self.assertEqual(pgada_output.prediction.shape, pgada_graph.response.shape)
        self.assertEqual(pgada_output.grain_attention.shape, (pgada_graph.x.shape[0] * pgada_graph.field.numel(), 1))
        pgada_output.prediction.sum().backward()

        multi_field_batch = collate_graph_curves([pgada_graph])
        self.assertEqual(multi_field_batch.x.shape[0], pgada_graph.x.shape[0])
        self.assertEqual(multi_field_batch.field.shape, pgada_graph.field.shape)
        multi_field_model = build_model(
            node_dim=physics_node_dim(pgada_config),
            config=ModelConfig(
                architecture="multi_field_gat",
                hidden_dim=16, edge_dim=8, field_dim=8, heads=4, layers=2,
                graph_feature_dim=1,
            ),
        )
        multi_field_output = multi_field_model(multi_field_batch, return_attention=True)
        self.assertEqual(multi_field_output.prediction.shape, pgada_graph.response.shape)
        multi_field_output.prediction.sum().backward()

        multi_field_self_model = build_model(
            node_dim=physics_node_dim(pgada_config),
            config=ModelConfig(
                architecture="multi_field_gat",
                hidden_dim=16, edge_dim=8, field_dim=8, heads=4, layers=2,
                graph_feature_dim=1,
                field_self_attention=True,
            ),
        )
        multi_field_self_output = multi_field_self_model(multi_field_batch)
        self.assertEqual(multi_field_self_output.prediction.shape, pgada_graph.response.shape)

        proxy_control_config = DataConfig(
            root=str(path.parent), crystal_symmetry="cubic-high-m-3m",
            node_physics_proxy=True, graph_physics_proxy=True,
            graph_size_features=True, physics_proxy_variant="dimensionless",
            node_physics_proxy_shuffle="intra_graph",
            graph_physics_proxy_shuffle="inter_graph",
            edge_orientation_features="raw_quat",
            split_seed=7,
        )
        proxy_control_stats = fit_normalization([raw], proxy_control_config)
        proxy_control_graph = transform_graph(raw, proxy_control_stats, proxy_control_config)
        self.assertEqual(proxy_control_graph.x.shape[1], physics_node_dim(proxy_control_config))
        self.assertEqual(proxy_control_graph.edge_attr.shape[1], edge_feature_dim(proxy_control_config))
        self.assertEqual(proxy_control_graph.graph_features.shape, (3,))
        proxy_batch = collate_curves([proxy_control_graph])
        proxy_model = build_model(
            node_dim=physics_node_dim(proxy_control_config),
            config=ModelConfig(
                architecture="proxy_mlp", hidden_dim=16, field_dim=8,
                graph_feature_dim=3,
            ),
        )
        proxy_output = proxy_model(proxy_batch)
        self.assertEqual(proxy_output.prediction.shape, proxy_control_graph.response.shape)
        proxy_output.prediction.sum().backward()

        rate_model = FCDAGAT(
            node_dim=7,
            config=ModelConfig(
                hidden_dim=16, edge_dim=8, field_dim=8, heads=4, layers=2,
                output_parameterization="positive_rate_integral",
            ),
        )
        rate_model.configure_output_normalization(stats.response_mean, stats.response_std)
        rate_output = rate_model(batch)
        physical_prediction = rate_output.prediction * stats.response_std + stats.response_mean
        self.assertAlmostEqual(float(physical_prediction[0].detach()), 0.0, places=8)
        self.assertTrue(torch.all(physical_prediction[1:] >= physical_prediction[:-1] - 1e-8))
        rate_output.prediction.sum().backward()

    def test_paper_compatible_split_and_original_model(self):
        root = Path(__file__).parents[1] / "data"
        config = DataConfig(
            root=str(root), remove_dummy=False, include_degree=True,
            representation="original", split_mode="paper_point_kfold",
            filter_negative_response=True, normalization_scope="all",
            split_seed=123, validation_fold=8, test_fold=9,
        )
        raw, manifest, all_graphs = split_raw_graphs(
            sorted(root.glob("structure-*"), key=lambda path: int(path.name.split("-")[1])),
            config,
        )
        self.assertEqual({name: len(graphs) for name, graphs in raw.items()}, {
            "train": 1831, "val": 228, "test": 228,
        })
        self.assertEqual(len(all_graphs), 492)
        self.assertEqual(len(manifest["graph_sequence"]), 492)
        stats = fit_normalization(all_graphs, config)
        items = [transform_graph(graph, stats, config) for graph in raw["train"][:2]]
        batch = collate_curves(items)
        model = OriginalCorrectedGCN(
            5, ModelConfig(architecture="original_gcn", original_hidden1=8,
                           original_hidden2=3, max_nodes=300)
        )
        output = model(batch)
        self.assertEqual(output.prediction.shape, (2,))
        dense_x, dense_adjacency = model._dense_inputs(batch)
        expected_h = model.activation(model.layer1(torch.bmm(dense_adjacency, dense_x)))
        expected_h = model.activation(model.layer2(torch.bmm(dense_adjacency, expected_h)))
        expected = model.readout(torch.cat([expected_h.flatten(1), batch.field[:, None]], dim=1)).squeeze(-1)
        torch.testing.assert_close(output.prediction, expected, atol=2e-6, rtol=2e-6)
        output.prediction.sum().backward()

        physics_config = DataConfig(
            root=str(root), remove_dummy=True, include_degree=False,
            representation="physics", split_mode="paper_point_kfold",
            filter_negative_response=True, normalization_scope="all",
            split_seed=123, validation_fold=8, test_fold=9,
        )
        physics_raw, physics_manifest, physics_all = split_raw_graphs(
            sorted(root.glob("structure-*"), key=lambda path: int(path.name.split("-")[1])),
            physics_config,
        )
        self.assertEqual(
            {name: len(graphs) for name, graphs in physics_raw.items()},
            {"train": 1831, "val": 228, "test": 228},
        )
        self.assertEqual(len(physics_all), 492)
        self.assertEqual(physics_manifest["points"], manifest["points"])
        physics_stats = fit_normalization(physics_all, physics_config)
        physics_batch = collate_curves([
            transform_graph(graph, physics_stats, physics_config)
            for graph in physics_raw["train"][:2]
        ])
        physics_model = FCDAGAT(
            node_dim=7,
            config=ModelConfig(hidden_dim=16, edge_dim=8, field_dim=8, heads=4, layers=2),
        )
        physics_output = physics_model(physics_batch)
        self.assertEqual(physics_output.prediction.shape, (2,))
        physics_output.prediction.sum().backward()

        field_config = DataConfig(
            root=str(root), remove_dummy=True, include_degree=False,
            representation="physics", split_mode="field_holdout",
            node_physics_proxy=True, graph_physics_proxy=True,
            validation_field=800.0, test_field=600.0,
        )
        field_raw, field_manifest, field_all = split_raw_graphs(
            sorted(root.glob("structure-*"), key=lambda path: int(path.name.split("-")[1])),
            field_config,
        )
        self.assertTrue(field_raw["train"])
        self.assertTrue(field_raw["val"])
        self.assertTrue(field_raw["test"])
        self.assertTrue(all(float(graph.field[0]) == 600.0 for graph in field_raw["test"]))
        self.assertTrue(all(float(graph.field[0]) == 800.0 for graph in field_raw["val"]))
        self.assertTrue(all(float(graph.field[0]) not in {600.0, 800.0} for graph in field_raw["train"]))
        self.assertEqual(field_manifest["test_field"], 600.0)
        self.assertEqual(len(field_all), 492)

    def test_double_ood_and_deepsets_forward(self):
        root = Path(__file__).parents[1] / "data"
        config = DataConfig(root=str(root), split_mode="double_ood", validation_field=500.0, test_field=800.0,
                            node_physics_proxy=True, graph_physics_proxy=True)
        raw, _, _ = split_raw_graphs(sorted(root.glob("structure-*"), key=lambda p: int(p.name.split("-")[1])), config)
        self.assertTrue(raw["train"] and raw["val"] and raw["test"])
        self.assertTrue(all(not np.any(np.isclose(graph.field, 800.0)) for graph in raw["train"]))
        self.assertTrue(all(np.allclose(graph.field, 500.0) for graph in raw["val"]))
        self.assertTrue(all(np.allclose(graph.field, 800.0) for graph in raw["test"]))
        stats = fit_normalization(raw["train"], config)
        graph = transform_graph(raw["train"][0], stats, config)
        batch = collate_curves([graph])
        model = DeepSets(physics_node_dim(config), ModelConfig(architecture="deepsets", hidden_dim=16, field_dim=8, graph_feature_dim=1))
        output = model(batch)
        self.assertEqual(output.prediction.shape, graph.response.shape)
        output.prediction.sum().backward()


if __name__ == "__main__":
    unittest.main()
