from __future__ import annotations

import json
import math
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import ExperimentConfig
from .data import (
    PolycrystalCurveDataset, collate_curves, collate_graph_curves, fit_normalization,
    physics_node_dim, split_raw_graphs, structure_directories,
)
from .losses import curve_loss
from .model import build_model


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build_datasets(config: ExperimentConfig):
    raw, manifest, all_graphs = split_raw_graphs(structure_directories(config.data.root), config.data)
    normalization_graphs = raw["train"] if config.data.normalization_scope == "train" else all_graphs
    stats = fit_normalization(normalization_graphs, config.data)
    datasets = {
        name: PolycrystalCurveDataset(graphs, stats, config.data)
        for name, graphs in raw.items()
    }
    return datasets, stats, manifest


def _epoch(
    model, loader, optimizer, device, monotonic_weight, response_mean, response_std,
    loss_weighting="curve",
):
    training = optimizer is not None
    model.train(training)
    total_squared = total_absolute = total_loss = 0.0
    count = loss_count = 0
    all_prediction = []
    all_target = []
    monotonic_violations = monotonic_pairs = violating_curves = curves_seen = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            batch = batch.to(device)
            output = model(batch)
            if loss_weighting == "point":
                loss = torch.mean((output.prediction - batch.response) ** 2)
            else:
                loss, _ = curve_loss(output.prediction, batch.response, batch.curve_ptr, monotonic_weight)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            error = (output.prediction - batch.response) * response_std
            physical_prediction = output.prediction.detach() * response_std + response_mean
            physical_target = batch.response.detach() * response_std + response_mean
            all_prediction.append(physical_prediction.cpu())
            all_target.append(physical_target.cpu())
            for start, end in zip(batch.curve_ptr[:-1].tolist(), batch.curve_ptr[1:].tolist()):
                decreases = physical_prediction[start:end - 1] > physical_prediction[start + 1:end]
                monotonic_violations += int(decreases.sum())
                monotonic_pairs += max(0, end - start - 1)
                violating_curves += int(bool(decreases.any()))
                curves_seen += 1
            total_squared += float(torch.sum(error ** 2))
            total_absolute += float(torch.sum(torch.abs(error)))
            curves = batch.curve_ptr.numel() - 1
            total_loss += float(loss) * curves
            loss_count += curves
            count += error.numel()
    prediction = torch.cat(all_prediction)
    target = torch.cat(all_target)
    residual_sum = float(torch.sum((prediction - target) ** 2))
    total_sum = float(torch.sum((target - target.mean()) ** 2))
    return {
        "loss": total_loss / loss_count,
        "rmse": math.sqrt(total_squared / count),
        "mae": total_absolute / count,
        "mare": total_absolute / max(float(torch.sum(torch.abs(target))), 1e-30),
        "r2": 1.0 - residual_sum / max(total_sum, 1e-30),
        "monotonic_pair_violation_rate": monotonic_violations / max(monotonic_pairs, 1),
        "monotonic_curve_violation_rate": violating_curves / max(curves_seen, 1),
    }


@torch.no_grad()
def _prediction_records(model, loader, device, stats):
    model.eval()
    records = []
    for batch in loader:
        batch = batch.to(device)
        output = model(batch)
        prediction = output.prediction * stats.response_std + stats.response_mean
        target = batch.response * stats.response_std + stats.response_mean
        field = batch.field * stats.field_std + stats.field_mean
        for curve_index, (start, end) in enumerate(zip(batch.curve_ptr[:-1].tolist(), batch.curve_ptr[1:].tolist())):
            structure_id = int(batch.structure_ids[curve_index])
            for point_index in range(start, end):
                predicted = float(prediction[point_index])
                observed = float(target[point_index])
                records.append({
                    "structure_id": structure_id,
                    "field": float(field[point_index]),
                    "target": observed,
                    "prediction": predicted,
                    "absolute_error": abs(predicted - observed),
                    "squared_error": (predicted - observed) ** 2,
                })
    return records


def train_experiment(config: ExperimentConfig) -> Path:
    """Train explicitly when called by the CLI; importing this module never trains."""
    seed_everything(config.training.seed)
    output_dir = Path(config.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    datasets, stats, split_manifest = build_datasets(config)
    stats.save(output_dir / "normalization.json")
    (output_dir / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    (output_dir / "splits.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")
    collate_fn = collate_graph_curves if config.model.architecture == "multi_field_gat" else collate_curves
    loaders = {
        name: DataLoader(
            dataset, batch_size=config.training.batch_size,
            shuffle=name == "train", num_workers=config.training.num_workers,
            collate_fn=collate_fn,
        )
        for name, dataset in datasets.items()
    }
    node_dim = 5 if config.data.representation == "original" else physics_node_dim(config.data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(node_dim, config.model).to(device)
    if hasattr(model, "configure_output_normalization"):
        model.configure_output_normalization(stats.response_mean, stats.response_std)
    (output_dir / "environment.json").write_text(json.dumps({
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(device),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameter_count": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }, indent=2), encoding="utf-8")
    optimizer_class = torch.optim.Adam if config.training.optimizer == "adam" else torch.optim.AdamW
    optimizer = optimizer_class(
        model.parameters(), lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    best = math.inf; stale = 0; history = []
    checkpoint = output_dir / "best.pt"
    for epoch in range(1, config.training.epochs + 1):
        train_metrics = _epoch(model, loaders["train"], optimizer, device, config.training.monotonic_weight, stats.response_mean, stats.response_std, config.training.loss_weighting)
        val_metrics = _epoch(model, loaders["val"], None, device, config.training.monotonic_weight, stats.response_mean, stats.response_std, config.training.loss_weighting)
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        if epoch == 1 or epoch % config.training.log_every == 0 or epoch == config.training.epochs:
            print(f"epoch={epoch:03d} train_rmse={train_metrics['rmse']:.6g} val_rmse={val_metrics['rmse']:.6g}")
        if not config.training.use_early_stopping:
            torch.save({"model": model.state_dict(), "node_dim": node_dim, "config": asdict(config)}, checkpoint)
        elif val_metrics["rmse"] < best:
            best = val_metrics["rmse"]; stale = 0
            torch.save({"model": model.state_dict(), "node_dim": node_dim, "config": asdict(config)}, checkpoint)
        else:
            stale += 1
            if config.training.use_early_stopping and stale >= config.training.patience:
                break
    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    saved = torch.load(checkpoint, map_location=device)
    model.load_state_dict(saved["model"])
    test_metrics = _epoch(model, loaders["test"], None, device, config.training.monotonic_weight, stats.response_mean, stats.response_std, config.training.loss_weighting)
    (output_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    test_predictions = _prediction_records(model, loaders["test"], device, stats)
    (output_dir / "test_predictions.json").write_text(json.dumps(test_predictions, indent=2), encoding="utf-8")
    return checkpoint
