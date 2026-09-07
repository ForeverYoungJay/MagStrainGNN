from pathlib import Path
import unittest

from fcda_gat.protocol import iter_protocol, protocol_summary


class ProtocolTests(unittest.TestCase):
    def test_all_resolved_experiments_are_valid(self):
        path = Path(__file__).parents[1] / "configs" / "protocol.json"
        runs = list(iter_protocol(path))
        self.assertEqual(len(runs), 120)
        self.assertEqual(len({name for name, _, _ in runs}), 24)
        self.assertEqual(len({seed for _, seed, _ in runs}), 5)
        self.assertEqual(protocol_summary(path)["resolved_configs_valid"], 120)

    def test_original_baseline_protocol(self):
        path = Path(__file__).parents[1] / "configs" / "original_protocol.json"
        runs = list(iter_protocol(path))
        self.assertEqual(len(runs), 20)
        compatible = [config for name, _, config in runs if name.endswith("paper_compatible")]
        self.assertTrue(all(config.data.split_seed == 123 for config in compatible))
        strict = [config for name, seed, config in runs if name.endswith("structure_holdout")]
        self.assertEqual([config.data.split_seed for config in strict], [
            seed for name, seed, _ in runs if name.endswith("structure_holdout")
        ])

    def test_fcda_gat_paper_point_protocol(self):
        path = Path(__file__).parents[1] / "configs" / "paper_point_fcda_protocol.json"
        runs = list(iter_protocol(path))
        self.assertEqual(len(runs), 10)
        self.assertEqual(len({name for name, _, _ in runs}), 2)
        self.assertTrue(all(config.data.split_seed == 123 for _, _, config in runs))
        self.assertTrue(all(config.data.split_mode == "paper_point_kfold" for _, _, config in runs))
        self.assertTrue(all(config.data.filter_negative_response for _, _, config in runs))
        self.assertTrue(all(config.data.normalization_scope == "all" for _, _, config in runs))
        self.assertTrue(all(config.training.loss_weighting == "point" for _, _, config in runs))

    def test_canonical_proxy_protocol(self):
        path = Path(__file__).parents[1] / "configs" / "canonical_proxy_protocol.json"
        runs = list(iter_protocol(path))
        self.assertEqual(len(runs), 75)
        self.assertEqual(len({name for name, _, _ in runs}), 15)
        self.assertEqual(len({seed for _, seed, _ in runs}), 5)
        self.assertEqual(protocol_summary(path)["resolved_configs_valid"], 75)
        self.assertTrue(all(config.training.output_dir.startswith("outputs/canonical_proxy/") for _, _, config in runs))

    def test_pgada_protocol(self):
        path = Path(__file__).parents[1] / "configs" / "pgada_protocol.json"
        runs = list(iter_protocol(path))
        self.assertEqual(len(runs), 25)
        self.assertEqual(len({name for name, _, _ in runs}), 5)
        self.assertEqual(len({seed for _, seed, _ in runs}), 5)
        self.assertEqual(protocol_summary(path)["resolved_configs_valid"], 25)
        self.assertTrue(all(config.training.output_dir.startswith("outputs/pgada/") for _, _, config in runs))

    def test_mfpa_protocol(self):
        path = Path(__file__).parents[1] / "configs" / "mfpa_protocol.json"
        runs = list(iter_protocol(path))
        self.assertEqual(len(runs), 25)
        self.assertEqual(len({name for name, _, _ in runs}), 5)
        self.assertEqual(len({seed for _, seed, _ in runs}), 5)
        self.assertEqual(protocol_summary(path)["resolved_configs_valid"], 25)
        self.assertTrue(all(config.training.output_dir.startswith("outputs/mfpa/") for _, _, config in runs))

    def test_field_holdout_protocol(self):
        path = Path(__file__).parents[1] / "configs" / "field_holdout_protocol.json"
        runs = list(iter_protocol(path))
        self.assertEqual(len(runs), 40)
        self.assertEqual(len({name for name, _, _ in runs}), 8)
        self.assertEqual(len({seed for _, seed, _ in runs}), 5)
        self.assertEqual(protocol_summary(path)["resolved_configs_valid"], 40)
        self.assertTrue(all(config.data.split_mode == "field_holdout" for _, _, config in runs))
        self.assertTrue(all(config.training.output_dir.startswith("outputs/field_holdout/") for _, _, config in runs))

    def test_double_ood_protocol(self):
        path = Path(__file__).parents[1] / "configs" / "double_ood_protocol.json"
        runs = list(iter_protocol(path))
        self.assertEqual(len(runs), 35)
        self.assertEqual(len({name for name, _, _ in runs}), 7)
        self.assertTrue(all(config.data.split_mode == "double_ood" for _, _, config in runs))

    def test_extrapolation_protocol(self):
        path = Path(__file__).parents[1] / "configs" / "extrapolation_protocol.json"
        runs = list(iter_protocol(path))
        self.assertEqual(len(runs), 20)
        self.assertEqual(len({name for name, _, _ in runs}), 4)
        self.assertTrue(all(config.data.test_field == 1000.0 for _, _, config in runs))
        self.assertTrue(all(config.data.validation_field == 800.0 for _, _, config in runs))


if __name__ == "__main__":
    unittest.main()
