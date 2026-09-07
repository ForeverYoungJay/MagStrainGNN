from __future__ import annotations

import json
import os
import random
import re
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from .config import DataConfig
from .geometry import (
    dream3d_bunge_passive_matrix, disorientation_quaternion_features,
    misorientation_angles,
)


_STRUCTURE_RE = re.compile(r"structure-(\d+)$")


@dataclass
class RawGraphCurve:
    structure_id: int
    node_ids: np.ndarray
    euler: np.ndarray
    volume: np.ndarray
    degree: np.ndarray
    source: np.ndarray
    target: np.ndarray
    field: np.ndarray
    response: np.ndarray
    removed_nodes: int = 0


@dataclass
class NormalizationStats:
    node_mean: list[float]
    node_std: list[float]
    edge_mean: list[float]
    edge_std: list[float]
    field_mean: float
    field_std: float
    response_mean: float
    response_std: float
    graph_feature_mean: list[float] = field(default_factory=list)
    graph_feature_std: list[float] = field(default_factory=list)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "NormalizationStats":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class GraphCurve:
    structure_id: int
    node_ids: Tensor
    x: Tensor
    volume: Tensor
    graph_features: Tensor
    edge_index: Tensor
    edge_attr: Tensor
    field: Tensor
    response: Tensor


@dataclass
class CurveBatch:
    x: Tensor
    volume: Tensor
    graph_features: Tensor
    edge_index: Tensor
    edge_attr: Tensor
    field: Tensor
    response: Tensor
    node_graph: Tensor
    field_graph: Tensor
    curve_ptr: Tensor
    structure_ids: Tensor
    node_ids: Tensor

    def to(self, device: torch.device | str) -> "CurveBatch":
        return CurveBatch(**{
            key: value.to(device) if isinstance(value, Tensor) else value
            for key, value in vars(self).items()
        })


def structure_directories(root: str | Path) -> list[Path]:
    paths: list[tuple[int, Path]] = []
    for path in Path(root).glob("structure-*"):
        match = _STRUCTURE_RE.search(path.name)
        if match and path.is_dir():
            paths.append((int(match.group(1)), path))
    return [path for _, path in sorted(paths)]


def load_raw_graph(
    path: str | Path,
    remove_dummy: bool = True,
    filter_negative_response: bool = False,
) -> RawGraphCurve:
    path = Path(path)
    match = _STRUCTURE_RE.search(path.name)
    if not match:
        raise ValueError(f"Invalid structure directory name: {path}")
    features = np.atleast_2d(np.loadtxt(path / "feature.txt", dtype=np.float64))
    adjacency = np.atleast_2d(np.loadtxt(path / "neighbor.txt", dtype=np.float64))
    properties = np.atleast_2d(np.loadtxt(path / "property.txt", dtype=np.float64))
    n = features.shape[0]
    if features.shape[1] != 6 or adjacency.shape != (n, n) or properties.shape[1] != 2:
        raise ValueError(f"Malformed files in {path}")
    if not np.allclose(adjacency, adjacency.T):
        raise ValueError(f"Adjacency is not symmetric in {path}")
    if not np.allclose(features[:, -1], adjacency.sum(axis=1)):
        raise ValueError(f"Stored degree disagrees with adjacency in {path}")

    physical_zero = np.all(np.isclose(features[:, 1:], 0.0), axis=1)
    isolated = np.isclose(adjacency.sum(axis=0) + adjacency.sum(axis=1), 0.0)
    dummy = physical_zero & isolated
    removed = int(dummy.sum()) if remove_dummy else 0
    if remove_dummy and removed:
        keep = ~dummy
        features = features[keep]
        adjacency = adjacency[np.ix_(keep, keep)]
    if filter_negative_response:
        properties = properties[np.min(properties, axis=1) >= 0.0]
    target, source = np.nonzero(adjacency > 0.5)
    order = np.argsort(properties[:, 0], kind="stable")
    return RawGraphCurve(
        structure_id=int(match.group(1)),
        node_ids=features[:, 0].astype(np.int64),
        euler=features[:, 1:4],
        volume=features[:, 4],
        degree=adjacency.sum(axis=1),
        source=source.astype(np.int64),
        target=target.astype(np.int64),
        field=properties[order, 0],
        response=properties[order, 1],
        removed_nodes=removed,
    )


def raw_edge_features(graph: RawGraphCurve, symmetry: str) -> np.ndarray:
    rotations = dream3d_bunge_passive_matrix(graph.euler)
    theta = misorientation_angles(rotations, graph.source, graph.target, symmetry)
    vi, vj = graph.volume[graph.source], graph.volume[graph.target]
    di, dj = graph.degree[graph.source], graph.degree[graph.target]
    return np.column_stack([
        theta / np.pi,
        np.abs(np.log(vi) - np.log(vj)),
        np.abs(vi - vj) / np.maximum(vi + vj, 1e-12),
        np.abs(di - dj),
    ])


def edge_feature_dim(config: DataConfig) -> int:
    orientation_dims = {"none": 0, "raw_quat": 10, "canonical_quat": 10, "symmetry_orbit": 20}
    return 4 + orientation_dims[config.edge_orientation_features]


def raw_augmented_edge_features(graph: RawGraphCurve, config: DataConfig) -> np.ndarray:
    base = raw_edge_features(graph, config.crystal_symmetry)
    if config.edge_orientation_features == "none":
        return base
    cache_root = Path(config.root) / ".edge_cache" / "v2" / config.edge_orientation_features
    cache_path = cache_root / f"structure-{graph.structure_id}.npy"
    if cache_path.exists():
        try:
            extra = np.load(cache_path)
            if extra.shape[0] == base.shape[0]:
                return np.column_stack([base, extra])
        except (OSError, ValueError):
            pass
    rotations = dream3d_bunge_passive_matrix(graph.euler)
    extra = disorientation_quaternion_features(
        rotations,
        graph.source,
        graph.target,
        config.edge_orientation_features,
    )
    cache_root.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_root / f".structure-{graph.structure_id}.{os.getpid()}.npy"
    try:
        np.save(tmp_path, extra)
        os.replace(tmp_path, cache_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return np.column_stack([base, extra])


def raw_topology_features(graph: RawGraphCurve, mode: str) -> np.ndarray:
    if mode == "none":
        return np.empty((graph.node_ids.size, 0), dtype=np.float64)
    degree = graph.degree.astype(np.float64)
    if mode == "degree":
        return degree[:, None]
    adjacency = np.zeros((graph.node_ids.size, graph.node_ids.size), dtype=np.float64)
    adjacency[graph.target, graph.source] = 1.0
    neighbor_degree_sum = adjacency @ degree
    neighbor_mean_degree = neighbor_degree_sum / np.maximum(degree, 1.0)
    triangles_twice = np.einsum("ij,jk,ki->i", adjacency, adjacency, adjacency)
    clustering = triangles_twice / np.maximum(degree * (degree - 1.0), 1.0)
    two_hop_reach = ((adjacency @ adjacency) > 0.0).astype(np.float64)
    two_hop_count = np.maximum(two_hop_reach.sum(axis=1) - degree - 1.0, 0.0)
    return np.column_stack([degree, clustering, neighbor_mean_degree, two_hop_count])


def saturation_magnetostriction_proxy(
    euler: np.ndarray,
    lambda_100: float = 0.0,
    lambda_111: float = 1.64e-3,
) -> np.ndarray:
    """High-field lambda_xx proxy for H parallel sample x.

    DREAM.3D/Bunge matrices here are passive sample-to-crystal rotations, so
    the sample x direction in each crystal frame is the first matrix column.
    """
    rotations = dream3d_bunge_passive_matrix(euler)
    a = rotations[..., :, 0]
    fourth_sum = np.sum(a ** 4, axis=-1)
    pair_sum = (
        (a[..., 0] ** 2) * (a[..., 1] ** 2)
        + (a[..., 1] ** 2) * (a[..., 2] ** 2)
        + (a[..., 2] ** 2) * (a[..., 0] ** 2)
    )
    return 1.5 * lambda_100 * (fourth_sum - 1.0 / 3.0) + 3.0 * lambda_111 * pair_sum


def dimensionless_crystallographic_response_proxy(euler: np.ndarray) -> np.ndarray:
    """Dimensionless orientation response ``1 - (a1^4 + a2^4 + a3^4)``.

    For the current Terfenol-D single-material data with ``lambda_100=0``,
    this is proportional to the saturation magnetostriction proxy but avoids
    implying that a fixed material constant contributes new sample-specific
    information.
    """
    rotations = dream3d_bunge_passive_matrix(euler)
    a = rotations[..., :, 0]
    return 1.0 - np.sum(a ** 4, axis=-1)


def base_node_physics_proxy(graph: RawGraphCurve, variant: str) -> np.ndarray:
    if variant == "material":
        return saturation_magnetostriction_proxy(graph.euler)
    if variant == "dimensionless":
        return dimensionless_crystallographic_response_proxy(graph.euler)
    raise ValueError(f"Unsupported physics proxy variant: {variant}")


def node_physics_proxy_values(graph: RawGraphCurve, config: DataConfig) -> np.ndarray:
    values = base_node_physics_proxy(graph, config.physics_proxy_variant)
    if config.node_physics_proxy_shuffle == "none":
        return values
    if config.node_physics_proxy_shuffle != "intra_graph":
        raise ValueError(f"Unsupported node proxy shuffle: {config.node_physics_proxy_shuffle}")
    rng = np.random.default_rng(config.split_seed * 1_000_003 + graph.structure_id)
    return values[rng.permutation(values.size)]


def graph_saturation_proxy(graph: RawGraphCurve, variant: str = "material") -> float:
    node_proxy = base_node_physics_proxy(graph, variant)
    return float(np.sum(graph.volume * node_proxy) / max(float(np.sum(graph.volume)), 1e-12))


def graph_size_features(graph: RawGraphCurve) -> np.ndarray:
    return np.asarray([float(graph.node_ids.size), float(np.mean(graph.volume))], dtype=np.float64)


@lru_cache(maxsize=32)
def _inter_graph_proxy_map(
    root: str,
    variant: str,
    split_seed: int,
    remove_dummy: bool,
    filter_negative_response: bool,
) -> dict[int, float]:
    paths = structure_directories(root)
    graphs = [
        load_raw_graph(path, remove_dummy=remove_dummy, filter_negative_response=filter_negative_response)
        for path in paths
    ]
    ids = np.asarray([graph.structure_id for graph in graphs], dtype=np.int64)
    values = np.asarray([graph_saturation_proxy(graph, variant) for graph in graphs], dtype=np.float64)
    rng = np.random.default_rng(split_seed * 9_176 + 17)
    shuffled = values[rng.permutation(values.size)]
    return {int(structure_id): float(value) for structure_id, value in zip(ids, shuffled)}


def graph_physics_proxy_values(graph: RawGraphCurve, config: DataConfig) -> np.ndarray:
    if not config.graph_physics_proxy:
        return np.asarray([], dtype=np.float64)
    if config.graph_physics_proxy_shuffle == "none":
        value = graph_saturation_proxy(graph, config.physics_proxy_variant)
    elif config.graph_physics_proxy_shuffle == "inter_graph":
        mapping = _inter_graph_proxy_map(
            str(Path(config.root).resolve()),
            config.physics_proxy_variant,
            config.split_seed,
            config.remove_dummy,
            config.filter_negative_response,
        )
        value = mapping[graph.structure_id]
    else:
        raise ValueError(f"Unsupported graph proxy shuffle: {config.graph_physics_proxy_shuffle}")
    return np.asarray([value], dtype=np.float64)


def raw_graph_features(graph: RawGraphCurve, config: DataConfig) -> np.ndarray:
    values = []
    graph_proxy = graph_physics_proxy_values(graph, config)
    if graph_proxy.size:
        values.extend(graph_proxy.tolist())
    if config.graph_size_features:
        values.extend(graph_size_features(graph).tolist())
    return np.asarray(values, dtype=np.float64)


def physics_node_dim(config: DataConfig) -> int:
    topology_dims = {"none": 0, "degree": 1, "structural": 4}
    return 7 + int(config.include_degree) + topology_dims[config.topology_features] + int(config.node_physics_proxy)


def _safe_mean_std(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    return mean, np.where(std < 1e-12, 1.0, std)


def fit_normalization(graphs: Sequence[RawGraphCurve], config: DataConfig) -> NormalizationStats:
    if not graphs:
        raise ValueError("Cannot fit normalization on an empty training split")
    if config.representation == "original":
        responses = np.concatenate([graph.response for graph in graphs])
        response_mean, response_std = _safe_mean_std(responses[:, None])
        return NormalizationStats(
            node_mean=[0.0] * 5, node_std=[1.0] * 5,
            edge_mean=[0.0] * edge_feature_dim(config), edge_std=[1.0] * edge_feature_dim(config),
            field_mean=0.0, field_std=10000.0,
            response_mean=float(response_mean[0]), response_std=float(response_std[0]),
            graph_feature_mean=[], graph_feature_std=[],
        )
    node_values = []
    edge_values = []
    for graph in graphs:
        continuous = [np.log(graph.volume)]
        if config.include_degree:
            continuous.append(graph.degree)
        topology = raw_topology_features(graph, config.topology_features)
        if topology.size:
            continuous.extend([topology[:, column] for column in range(topology.shape[1])])
        if config.node_physics_proxy:
            continuous.append(node_physics_proxy_values(graph, config))
        node_values.append(np.column_stack(continuous))
        edge_values.append(raw_augmented_edge_features(graph, config))
    node_mean, node_std = _safe_mean_std(np.concatenate(node_values))
    edge_mean, edge_std = _safe_mean_std(np.concatenate(edge_values))
    fields = np.concatenate([graph.field for graph in graphs])
    responses = np.concatenate([graph.response for graph in graphs])
    field_mean, field_std = _safe_mean_std(fields[:, None])
    response_mean, response_std = _safe_mean_std(responses[:, None])
    if config.graph_physics_proxy:
        graph_feature_mean, graph_feature_std = _safe_mean_std(np.asarray([
            raw_graph_features(graph, config) for graph in graphs
        ]))
    elif config.graph_size_features:
        graph_feature_mean, graph_feature_std = _safe_mean_std(np.asarray([
            raw_graph_features(graph, config) for graph in graphs
        ]))
    else:
        graph_feature_mean, graph_feature_std = np.asarray([]), np.asarray([])
    return NormalizationStats(
        node_mean=node_mean.tolist(), node_std=node_std.tolist(),
        edge_mean=edge_mean.tolist(), edge_std=edge_std.tolist(),
        field_mean=float(field_mean[0]), field_std=float(field_std[0]),
        response_mean=float(response_mean[0]), response_std=float(response_std[0]),
        graph_feature_mean=graph_feature_mean.tolist(),
        graph_feature_std=graph_feature_std.tolist(),
    )


def transform_graph(graph: RawGraphCurve, stats: NormalizationStats, config: DataConfig) -> GraphCurve:
    if config.representation == "original":
        volume_mean, volume_std = _safe_mean_std(graph.volume[:, None])
        degree_mean, degree_std = _safe_mean_std(graph.degree[:, None])
        x = np.column_stack([
            graph.euler,
            (graph.volume - volume_mean[0]) / volume_std[0],
            (graph.degree - degree_mean[0]) / degree_std[0],
        ])
        edge_attr = np.zeros((graph.source.size, edge_feature_dim(config)), dtype=np.float64)
        field = graph.field / 10000.0
        response = (graph.response - stats.response_mean) / stats.response_std
        return GraphCurve(
            structure_id=graph.structure_id,
            node_ids=torch.tensor(graph.node_ids, dtype=torch.long),
            x=torch.tensor(x, dtype=torch.float32),
            volume=torch.tensor(graph.volume, dtype=torch.float32),
            graph_features=torch.empty((0,), dtype=torch.float32),
            edge_index=torch.tensor(np.stack([graph.source, graph.target]), dtype=torch.long),
            edge_attr=torch.tensor(edge_attr, dtype=torch.float32),
            field=torch.tensor(field, dtype=torch.float32),
            response=torch.tensor(response, dtype=torch.float32),
        )
    angles = graph.euler
    periodic = np.column_stack([
        np.sin(angles[:, 0]), np.cos(angles[:, 0]),
        np.sin(angles[:, 1]), np.cos(angles[:, 1]),
        np.sin(angles[:, 2]), np.cos(angles[:, 2]),
    ])
    continuous = [np.log(graph.volume)]
    if config.include_degree:
        continuous.append(graph.degree)
    topology = raw_topology_features(graph, config.topology_features)
    if topology.size:
        continuous.extend([topology[:, column] for column in range(topology.shape[1])])
    if config.node_physics_proxy:
        continuous.append(node_physics_proxy_values(graph, config))
    continuous_array = np.column_stack(continuous)
    continuous_array = (
        continuous_array - np.asarray(stats.node_mean)
    ) / np.asarray(stats.node_std)
    x = np.column_stack([periodic, continuous_array])
    edge_attr = raw_augmented_edge_features(graph, config)
    edge_attr = (edge_attr - np.asarray(stats.edge_mean)) / np.asarray(stats.edge_std)
    field = (graph.field - stats.field_mean) / stats.field_std
    response = (graph.response - stats.response_mean) / stats.response_std
    graph_feature_values = raw_graph_features(graph, config)
    if graph_feature_values.size:
        graph_features = (
            graph_feature_values - np.asarray(stats.graph_feature_mean)
        ) / np.asarray(stats.graph_feature_std)
    else:
        graph_features = np.asarray([], dtype=np.float64)
    return GraphCurve(
        structure_id=graph.structure_id,
        node_ids=torch.tensor(graph.node_ids, dtype=torch.long),
        x=torch.tensor(x, dtype=torch.float32),
        volume=torch.tensor(graph.volume, dtype=torch.float32),
        graph_features=torch.tensor(graph_features, dtype=torch.float32),
        edge_index=torch.tensor(np.stack([graph.source, graph.target]), dtype=torch.long),
        edge_attr=torch.tensor(edge_attr, dtype=torch.float32),
        field=torch.tensor(field, dtype=torch.float32),
        response=torch.tensor(response, dtype=torch.float32),
    )


def split_paths(paths: Sequence[Path], config: DataConfig) -> dict[str, list[Path]]:
    indices = np.arange(len(paths))
    rng = np.random.default_rng(config.split_seed)
    rng.shuffle(indices)
    train_end = int(len(paths) * config.train_fraction)
    val_end = train_end + int(len(paths) * config.val_fraction)
    return {
        "train": [paths[i] for i in indices[:train_end]],
        "val": [paths[i] for i in indices[train_end:val_end]],
        "test": [paths[i] for i in indices[val_end:]],
    }


def rewire_raw_graph(graph: RawGraphCurve, seed: int, passes: int = 10) -> RawGraphCurve:
    """Degree-preserving double-edge swaps used only as a graph control."""
    rng = np.random.default_rng(seed)
    undirected = np.stack([graph.source, graph.target], axis=1)
    undirected = undirected[undirected[:, 0] < undirected[:, 1]].copy()
    if undirected.shape[0] < 2:
        return graph
    edges = {tuple(edge) for edge in undirected.tolist()}
    for _ in range(max(10, passes * len(undirected))):
        first, second = rng.choice(len(undirected), size=2, replace=False)
        a, b = map(int, undirected[first])
        c, d = map(int, undirected[second])
        if len({a, b, c, d}) < 4:
            continue
        candidates = [(min(a, d), max(a, d)), (min(c, b), max(c, b))]
        if candidates[0][0] == candidates[0][1] or candidates[1][0] == candidates[1][1]:
            continue
        if candidates[0] in edges or candidates[1] in edges:
            continue
        edges.remove((min(a, b), max(a, b)))
        edges.remove((min(c, d), max(c, d)))
        edges.update(candidates)
        undirected[first], undirected[second] = candidates
    directed = np.concatenate([undirected, undirected[:, ::-1]], axis=0)
    return replace(graph, source=directed[:, 0].astype(np.int64), target=directed[:, 1].astype(np.int64))


def _load_configured_graph(path: Path, config: DataConfig) -> RawGraphCurve:
    graph = load_raw_graph(path, config.remove_dummy, config.filter_negative_response)
    if config.rewire_edges:
        graph = rewire_raw_graph(graph, config.rewire_seed_offset + graph.structure_id)
    return graph


def _paper_kfold_indices(size: int, folds: int, seed: int) -> list[np.ndarray]:
    """Match sklearn KFold(shuffle=True, random_state=seed) without sklearn."""
    indices = np.arange(size)
    np.random.RandomState(seed).shuffle(indices)
    fold_sizes = np.full(folds, size // folds, dtype=int)
    fold_sizes[:size % folds] += 1
    result = []
    current = 0
    for fold_size in fold_sizes:
        result.append(indices[current:current + fold_size])
        current += fold_size
    return result


def split_raw_graphs(
    paths: Sequence[Path], config: DataConfig
) -> tuple[dict[str, list[RawGraphCurve]], dict[str, object], list[RawGraphCurve]]:
    """Load and split either independent structures or paper-compatible points."""
    if config.split_mode == "structure":
        path_split = split_paths(paths, config)
        raw = {
            name: [
                _load_configured_graph(path, config)
                for path in selected
            ]
            for name, selected in path_split.items()
        }
        all_graphs = [graph for name in ("train", "val", "test") for graph in raw[name]]
        manifest = {name: [path.name for path in selected] for name, selected in path_split.items()}
        return raw, manifest, all_graphs

    if config.split_mode in {"field_holdout", "double_ood"}:
        ordered_paths = list(paths)
        random.Random(config.split_seed).shuffle(ordered_paths)
        ordered_graphs = [
            _load_configured_graph(path, config)
            for path in ordered_paths
        ]
        raw: dict[str, list[RawGraphCurve]] = {"train": [], "val": [], "test": []}
        point_manifest: dict[str, list[dict[str, float | int]]] = {"train": [], "val": [], "test": []}
        structure_split = split_paths(ordered_paths, config) if config.split_mode == "double_ood" else None
        structure_names = {
            path.name: name
            for name, selected in (structure_split or {}).items()
            for path in selected
        }
        for graph_index, graph in enumerate(ordered_graphs):
            if config.split_mode == "double_ood":
                split_name = structure_names[f"structure-{graph.structure_id}"]
                if split_name == "train":
                    mask = ~np.isclose(graph.field, config.test_field)
                elif split_name == "val":
                    mask = np.isclose(graph.field, config.validation_field)
                else:
                    mask = np.isclose(graph.field, config.test_field)
                if not np.any(mask):
                    continue
                raw[split_name].append(replace(graph, field=graph.field[mask], response=graph.response[mask]))
                point_manifest[split_name].append({
                    "structure_id": graph.structure_id,
                    "fields": [float(value) for value in graph.field[mask]],
                })
                continue
            for point_index, field_value in enumerate(graph.field):
                if np.isclose(field_value, config.test_field):
                    split_name = "test"
                elif np.isclose(field_value, config.validation_field):
                    split_name = "val"
                else:
                    split_name = "train"
                raw[split_name].append(replace(
                    graph,
                    field=graph.field[point_index:point_index + 1],
                    response=graph.response[point_index:point_index + 1],
                ))
                point_manifest[split_name].append({
                    "graph_index": graph_index,
                    "point_index": point_index,
                    "structure_id": graph.structure_id,
                    "field": float(field_value),
                })
        if not raw["train"] or not raw["val"] or not raw["test"]:
            raise ValueError(
                "field_holdout produced an empty split; check validation_field and test_field"
            )
        manifest: dict[str, object] = {
            "graph_sequence": [path.name for path in ordered_paths],
            "validation_field": config.validation_field,
            "test_field": config.test_field,
            "points": point_manifest,
        }
        if config.split_mode == "double_ood":
            manifest["split_mode"] = "double_ood"
            manifest["structure_splits"] = {
                name: [path.name for path in selected]
                for name, selected in structure_split.items()
            }
        return raw, manifest, ordered_graphs

    ordered_paths = list(paths)
    random.Random(config.split_seed).shuffle(ordered_paths)
    ordered_graphs = [
        _load_configured_graph(path, config)
        for path in ordered_paths
    ]
    point_refs = [
        (graph_index, point_index)
        for graph_index, graph in enumerate(ordered_graphs)
        for point_index in range(graph.field.size)
    ]
    folds = _paper_kfold_indices(len(point_refs), config.folds, config.split_seed)
    fold_for_point = np.empty(len(point_refs), dtype=int)
    for fold, point_indices in enumerate(folds):
        fold_for_point[point_indices] = fold
    selected = {
        "val": {config.validation_fold},
        "test": {config.test_fold},
        "train": set(range(config.folds)) - {config.validation_fold, config.test_fold},
    }
    raw: dict[str, list[RawGraphCurve]] = {"train": [], "val": [], "test": []}
    manifest: dict[str, object] = {
        "graph_sequence": [path.name for path in ordered_paths],
        "folds": config.folds,
        "validation_fold": config.validation_fold,
        "test_fold": config.test_fold,
    }
    point_manifest: dict[str, list[dict[str, float | int]]] = {"train": [], "val": [], "test": []}
    for flat_index, ((graph_index, point_index), fold) in enumerate(zip(point_refs, fold_for_point)):
        split_name = next(name for name, split_folds in selected.items() if int(fold) in split_folds)
        graph = ordered_graphs[graph_index]
        raw[split_name].append(replace(
            graph,
            field=graph.field[point_index:point_index + 1],
            response=graph.response[point_index:point_index + 1],
        ))
        point_manifest[split_name].append({
            "flat_index": flat_index,
            "fold": int(fold),
            "structure_id": graph.structure_id,
            "field": float(graph.field[point_index]),
        })
    manifest["points"] = point_manifest
    return raw, manifest, ordered_graphs


class PolycrystalCurveDataset(Dataset[GraphCurve]):
    def __init__(self, graphs: Iterable[RawGraphCurve], stats: NormalizationStats, config: DataConfig):
        self.graphs = [transform_graph(graph, stats, config) for graph in graphs]

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, index: int) -> GraphCurve:
        return self.graphs[index]


def collate_curves(items: Sequence[GraphCurve]) -> CurveBatch:
    """Expand each graph once per field while retaining curve boundaries."""
    xs, volumes, graph_features, edges, edge_attrs, fields, responses, node_graph, node_ids = [], [], [], [], [], [], [], [], []
    curve_ptr = [0]
    structure_ids = []
    node_offset = 0
    graph_index = 0
    for item in items:
        structure_ids.append(item.structure_id)
        for k in range(item.field.numel()):
            xs.append(item.x)
            volumes.append(item.volume)
            graph_features.append(item.graph_features)
            edges.append(item.edge_index + node_offset)
            edge_attrs.append(item.edge_attr)
            fields.append(item.field[k])
            responses.append(item.response[k])
            node_graph.append(torch.full((item.x.shape[0],), graph_index, dtype=torch.long))
            node_ids.append(item.node_ids)
            node_offset += item.x.shape[0]
            graph_index += 1
        curve_ptr.append(graph_index)
    return CurveBatch(
        x=torch.cat(xs), volume=torch.cat(volumes),
        graph_features=torch.stack(graph_features),
        edge_index=torch.cat(edges, dim=1), edge_attr=torch.cat(edge_attrs),
        field=torch.stack(fields), response=torch.stack(responses),
        node_graph=torch.cat(node_graph),
        field_graph=torch.arange(graph_index, dtype=torch.long),
        curve_ptr=torch.tensor(curve_ptr, dtype=torch.long),
        structure_ids=torch.tensor(structure_ids, dtype=torch.long),
        node_ids=torch.cat(node_ids),
    )


def collate_graph_curves(items: Sequence[GraphCurve]) -> CurveBatch:
    """Batch each microstructure once while keeping all field points together.

    This is used by multi-field models that encode each graph once and then
    query the grain embeddings with every field token in the same response
    curve.
    """
    xs, volumes, graph_features, edges, edge_attrs, fields, responses, node_graph, node_ids = [], [], [], [], [], [], [], [], []
    field_graph = []
    curve_ptr = [0]
    structure_ids = []
    node_offset = 0
    for graph_index, item in enumerate(items):
        structure_ids.append(item.structure_id)
        xs.append(item.x)
        volumes.append(item.volume)
        graph_features.append(item.graph_features)
        edges.append(item.edge_index + node_offset)
        edge_attrs.append(item.edge_attr)
        fields.append(item.field)
        responses.append(item.response)
        node_graph.append(torch.full((item.x.shape[0],), graph_index, dtype=torch.long))
        field_graph.append(torch.full((item.field.numel(),), graph_index, dtype=torch.long))
        node_ids.append(item.node_ids)
        node_offset += item.x.shape[0]
        curve_ptr.append(curve_ptr[-1] + item.field.numel())
    return CurveBatch(
        x=torch.cat(xs), volume=torch.cat(volumes),
        graph_features=torch.stack(graph_features),
        edge_index=torch.cat(edges, dim=1), edge_attr=torch.cat(edge_attrs),
        field=torch.cat(fields), response=torch.cat(responses),
        node_graph=torch.cat(node_graph), field_graph=torch.cat(field_graph),
        curve_ptr=torch.tensor(curve_ptr, dtype=torch.long),
        structure_ids=torch.tensor(structure_ids, dtype=torch.long),
        node_ids=torch.cat(node_ids),
    )
