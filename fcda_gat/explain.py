from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .data import GraphCurve, NormalizationStats, collate_curves
from .model import FCDAGAT


@torch.no_grad()
def export_attention(
    model: FCDAGAT,
    graph: GraphCurve,
    stats: NormalizationStats,
    output_path: str | Path,
    device: torch.device | str = "cpu",
) -> Path:
    """Export field-resolved local and global attention for one structure.

    The NPZ contains original grain IDs, directed edge endpoints, one attention
    map per field, and predictions transformed back to physical response units.
    """
    model = model.to(device).eval()
    batch = collate_curves([graph]).to(device)
    output = model(batch, return_attention=True)
    if output.local_attention is None or output.grain_attention is None:
        raise RuntimeError("Model did not return attention tensors")
    node_count = graph.x.shape[0]
    edge_count = graph.edge_index.shape[1]
    field_count = graph.field.numel()
    local = output.local_attention[-1].mean(dim=1).reshape(field_count, edge_count)
    grain = output.grain_attention.squeeze(-1).reshape(field_count, node_count)
    prediction = output.prediction * stats.response_std + stats.response_mean
    field = graph.field * stats.field_std + stats.field_mean
    source_ids = graph.node_ids[graph.edge_index[0]]
    target_ids = graph.node_ids[graph.edge_index[1]]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        structure_id=np.asarray(graph.structure_id),
        field=field.cpu().numpy(),
        prediction=prediction.cpu().numpy(),
        grain_ids=graph.node_ids.cpu().numpy(),
        grain_attention=grain.cpu().numpy(),
        edge_source_ids=source_ids.cpu().numpy(),
        edge_target_ids=target_ids.cpu().numpy(),
        local_attention=local.cpu().numpy(),
    )
    return output_path

