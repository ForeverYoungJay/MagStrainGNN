from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np


def audit_dataset(root: str | Path) -> dict[str, object]:
    root = Path(root)
    paths = sorted(
        root.glob("structure-*"),
        key=lambda p: int(re.search(r"(\d+)$", p.name).group(1)),  # type: ignore[union-attr]
    )
    result: dict[str, object] = {
        "structures": len(paths), "valid": 0, "dummy_node_structures": 0,
        "degree_matches": 0, "symmetric_adjacency": 0,
        "strictly_monotonic_curves": 0, "curve_point_counts": {}, "errors": [],
    }
    point_counts: dict[int, int] = {}
    fields, responses, node_counts, euler_values = [], [], [], []
    for path in paths:
        try:
            feature = np.atleast_2d(np.loadtxt(path / "feature.txt"))
            adjacency = np.atleast_2d(np.loadtxt(path / "neighbor.txt"))
            prop = np.atleast_2d(np.loadtxt(path / "property.txt"))
            n = feature.shape[0]
            if feature.shape[1] != 6 or adjacency.shape != (n, n) or prop.shape[1] != 2:
                raise ValueError("incompatible array shapes")
            result["valid"] = int(result["valid"]) + 1
            dummy = np.all(np.isclose(feature[:, 1:], 0), axis=1)
            isolated = np.isclose(adjacency.sum(0) + adjacency.sum(1), 0)
            result["dummy_node_structures"] = int(result["dummy_node_structures"]) + int(np.any(dummy & isolated))
            result["degree_matches"] = int(result["degree_matches"]) + int(np.allclose(feature[:, -1], adjacency.sum(1)))
            result["symmetric_adjacency"] = int(result["symmetric_adjacency"]) + int(np.allclose(adjacency, adjacency.T))
            ordered = prop[np.argsort(prop[:, 0])]
            result["strictly_monotonic_curves"] = int(result["strictly_monotonic_curves"]) + int(np.all(np.diff(ordered[:, 1]) >= 0))
            point_counts[len(prop)] = point_counts.get(len(prop), 0) + 1
            fields.extend(prop[:, 0]); responses.extend(prop[:, 1]); node_counts.append(n)
            non_dummy = ~np.all(np.isclose(feature[:, 1:], 0), axis=1)
            euler_values.append(feature[non_dummy, 1:4])
        except Exception as exc:
            result["errors"].append({"structure": path.name, "error": str(exc)})  # type: ignore[union-attr]
    result["curve_point_counts"] = {str(k): v for k, v in sorted(point_counts.items())}
    if fields:
        euler = np.concatenate(euler_values)
        result.update({
            "node_count_range": [min(node_counts), max(node_counts)],
            "field_range": [min(fields), max(fields)],
            "response_range": [min(responses), max(responses)],
            "euler_ranges_radian": {
                "phi1": [float(euler[:, 0].min()), float(euler[:, 0].max())],
                "Phi": [float(euler[:, 1].min()), float(euler[:, 1].max())],
                "phi2": [float(euler[:, 2].min()), float(euler[:, 2].max())]
            },
        })
    return result


def format_audit(result: dict[str, object]) -> str:
    return json.dumps(result, ensure_ascii=False, indent=2)
