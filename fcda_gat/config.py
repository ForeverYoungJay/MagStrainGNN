from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class DataConfig:
    root: str = "data"
    remove_dummy: bool = True
    include_degree: bool = False
    orientation_convention: str = "dream3d_bunge_zxz_passive"
    angle_unit: str = "radian"
    crystal_symmetry: str = "cubic-high-m-3m"
    split_seed: int = 42
    train_fraction: float = 0.7
    val_fraction: float = 0.15
    representation: str = "physics"
    topology_features: str = "none"
    node_physics_proxy: bool = False
    graph_physics_proxy: bool = False
    graph_size_features: bool = False
    physics_proxy_variant: str = "material"
    node_physics_proxy_shuffle: str = "none"
    graph_physics_proxy_shuffle: str = "none"
    edge_orientation_features: str = "none"
    split_mode: str = "structure"
    rewire_edges: bool = False
    rewire_seed_offset: int = 1000003
    filter_negative_response: bool = False
    normalization_scope: str = "train"
    folds: int = 10
    validation_fold: int = 8
    test_fold: int = 9
    validation_field: float = 400.0
    test_field: float = 600.0


@dataclass
class ModelConfig:
    architecture: str = "fcda_gat"
    hidden_dim: int = 32
    edge_input_dim: int = 4
    edge_dim: int = 16
    field_dim: int = 16
    graph_feature_dim: int = 0
    heads: int = 4
    layers: int = 2
    dropout: float = 0.1
    message_passing: str = "attention"
    use_edge_features: bool = True
    condition_local_on_field: bool = True
    pooling: str = "attention"
    condition_global_on_field: bool = True
    physics_guided_local_attention: bool = False
    residual_attention_prior: bool = False
    field_self_attention: bool = False
    node_physics_feature_index: int = -1
    graph_physics_feature_index: int = 0
    use_virtual_node: bool = False
    output_parameterization: str = "direct"
    max_nodes: int = 300
    original_hidden1: int = 60
    original_hidden2: int = 3
    original_activation: str = "sigmoid"


@dataclass
class TrainingConfig:
    seed: int = 42
    epochs: int = 300
    batch_size: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    monotonic_weight: float = 0.05
    patience: int = 40
    num_workers: int = 0
    output_dir: str = "outputs/default"
    optimizer: str = "adamw"
    use_early_stopping: bool = True
    loss_weighting: str = "curve"
    log_every: int = 1


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def load_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open(encoding="utf-8") as handle:
        raw: dict[str, Any] = json.load(handle)
    return config_from_dict(raw)


def config_from_dict(raw: dict[str, Any]) -> ExperimentConfig:
    config = ExperimentConfig(
        data=DataConfig(**raw.get("data", {})),
        model=ModelConfig(**raw.get("model", {})),
        training=TrainingConfig(**raw.get("training", {})),
    )
    if not 0 < config.data.train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0 <= config.data.val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    if config.data.train_fraction + config.data.val_fraction >= 1:
        raise ValueError("train_fraction + val_fraction must be less than 1")
    if config.data.orientation_convention != "dream3d_bunge_zxz_passive":
        raise ValueError("Only DREAM.3D passive Bunge ZXZ orientation matrices are supported")
    if config.data.angle_unit != "radian":
        raise ValueError("Euler angles must be in radians")
    if config.data.crystal_symmetry not in {"none", "cubic-high-m-3m"}:
        raise ValueError("crystal_symmetry must be 'none' or 'cubic-high-m-3m'")
    if config.data.representation not in {"physics", "original"}:
        raise ValueError("representation must be 'physics' or 'original'")
    if config.data.topology_features not in {"none", "degree", "structural"}:
        raise ValueError("topology_features must be 'none', 'degree', or 'structural'")
    if config.data.representation == "original" and config.data.topology_features != "none":
        raise ValueError("topology_features are only supported for physics representation")
    if config.data.representation == "original" and (
        config.data.node_physics_proxy or config.data.graph_physics_proxy or config.data.graph_size_features
    ):
        raise ValueError("physics proxies are only supported for physics representation")
    if config.data.physics_proxy_variant not in {"material", "dimensionless"}:
        raise ValueError("physics_proxy_variant must be 'material' or 'dimensionless'")
    if config.data.node_physics_proxy_shuffle not in {"none", "intra_graph"}:
        raise ValueError("node_physics_proxy_shuffle must be 'none' or 'intra_graph'")
    if config.data.graph_physics_proxy_shuffle not in {"none", "inter_graph"}:
        raise ValueError("graph_physics_proxy_shuffle must be 'none' or 'inter_graph'")
    if config.data.edge_orientation_features not in {"none", "raw_quat", "canonical_quat", "symmetry_orbit"}:
        raise ValueError("edge_orientation_features must be 'none', 'raw_quat', 'canonical_quat', or 'symmetry_orbit'")
    if config.data.representation == "original" and config.data.edge_orientation_features != "none":
        raise ValueError("edge orientation features are only supported for physics representation")
    if config.data.split_mode not in {"structure", "paper_point_kfold", "field_holdout", "double_ood"}:
        raise ValueError("split_mode must be 'structure', 'paper_point_kfold', 'field_holdout', or 'double_ood'")
    if config.data.split_mode in {"field_holdout", "double_ood"} and abs(config.data.validation_field - config.data.test_field) < 1e-12:
        raise ValueError("validation_field and test_field must differ for field_holdout")
    if config.data.normalization_scope not in {"train", "all"}:
        raise ValueError("normalization_scope must be 'train' or 'all'")
    if not 0 <= config.data.validation_fold < config.data.folds:
        raise ValueError("validation_fold must be inside the configured folds")
    if not 0 <= config.data.test_fold < config.data.folds:
        raise ValueError("test_fold must be inside the configured folds")
    if config.data.validation_fold == config.data.test_fold:
        raise ValueError("validation_fold and test_fold must differ")
    if config.model.architecture not in {"fcda_gat", "original_gcn", "proxy_mlp", "deepsets", "multi_field_gat", "proxy_residual_fcda"}:
        raise ValueError("architecture must be 'fcda_gat', 'original_gcn', 'proxy_mlp', 'deepsets', 'multi_field_gat', or 'proxy_residual_fcda'")
    if config.model.message_passing not in {"attention", "gcn"}:
        raise ValueError("message_passing must be 'attention' or 'gcn'")
    if config.model.pooling not in {"attention", "volume_attention", "mean", "physics_query_attention"}:
        raise ValueError("pooling must be 'attention', 'volume_attention', 'mean', or 'physics_query_attention'")
    if config.model.output_parameterization not in {"direct", "positive_rate_integral"}:
        raise ValueError("output_parameterization must be 'direct' or 'positive_rate_integral'")
    expected_graph_features = int(config.data.graph_physics_proxy) + 2 * int(config.data.graph_size_features)
    if config.model.graph_feature_dim != expected_graph_features:
        raise ValueError("model.graph_feature_dim must match graph proxy and size features")
    if config.model.architecture in {"proxy_mlp", "multi_field_gat", "proxy_residual_fcda"} and expected_graph_features < 1:
        raise ValueError(f"{config.model.architecture} requires at least one graph-level feature")
    if (config.model.physics_guided_local_attention or config.model.pooling == "physics_query_attention") and not config.data.node_physics_proxy:
        raise ValueError("physics-guided attention requires data.node_physics_proxy")
    if (config.model.physics_guided_local_attention or config.model.pooling == "physics_query_attention") and not config.data.graph_physics_proxy:
        raise ValueError("physics-guided attention requires data.graph_physics_proxy")
    if config.model.residual_attention_prior and not config.model.physics_guided_local_attention:
        raise ValueError("residual_attention_prior requires physics_guided_local_attention")
    edge_orientation_dims = {"none": 0, "raw_quat": 10, "canonical_quat": 10, "symmetry_orbit": 20}
    expected_edge_input_dim = 4 + edge_orientation_dims[config.data.edge_orientation_features]
    if config.model.edge_input_dim != expected_edge_input_dim:
        raise ValueError("model.edge_input_dim must match data.edge_orientation_features")
    if config.model.original_activation not in {"sigmoid", "relu"}:
        raise ValueError("original_activation must be 'sigmoid' or 'relu'")
    if config.training.optimizer not in {"adam", "adamw"}:
        raise ValueError("optimizer must be 'adam' or 'adamw'")
    if config.training.loss_weighting not in {"curve", "point"}:
        raise ValueError("loss_weighting must be 'curve' or 'point'")
    if config.training.log_every < 1:
        raise ValueError("log_every must be positive")
    return config
