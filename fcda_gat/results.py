from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from .protocol import iter_protocol


def summarize_protocol(path: str | Path) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, float]]] = {}
    missing: list[str] = []
    for experiment, seed, config in iter_protocol(path):
        metrics_path = Path(config.training.output_dir) / "test_metrics.json"
        if not metrics_path.exists():
            missing.append(f"{experiment}/seed-{seed}")
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        grouped.setdefault(experiment, []).append(metrics)
    summary: dict[str, Any] = {}
    for experiment, runs in grouped.items():
        keys = sorted(set.intersection(*(set(run) for run in runs)))
        summary[experiment] = {
            "completed_seeds": len(runs),
            "metrics": {
                key: {
                    "mean": mean(float(run[key]) for run in runs),
                    "std": stdev(float(run[key]) for run in runs) if len(runs) > 1 else 0.0,
                }
                for key in keys
            },
        }
    return {
        "experiments": summary,
        "completed_runs": sum(len(runs) for runs in grouped.values()),
        "missing_runs": missing,
    }
