from __future__ import annotations

import copy
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterator

from .config import ExperimentConfig, config_from_dict


def _set_dotted(mapping: dict[str, Any], dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    cursor = mapping
    for key in keys[:-1]:
        cursor = cursor[key]
    cursor[keys[-1]] = value


def load_protocol(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    protocol = json.loads(path.read_text(encoding="utf-8"))
    required = {"base_config", "seeds", "experiments"}
    if not required.issubset(protocol):
        raise ValueError(f"Protocol is missing keys: {sorted(required - set(protocol))}")
    base_path = (path.parent / protocol["base_config"]).resolve()
    protocol["_base"] = json.loads(base_path.read_text(encoding="utf-8"))
    return protocol


def resolve_experiment(
    protocol: dict[str, Any], experiment: str, seed: int
) -> ExperimentConfig:
    if experiment not in protocol["experiments"]:
        raise KeyError(f"Unknown experiment: {experiment}")
    raw = copy.deepcopy(protocol["_base"])
    for dotted_key, value in protocol["experiments"][experiment].items():
        _set_dotted(raw, dotted_key, value)
    if "data.split_seed" not in protocol["experiments"][experiment]:
        raw["data"]["split_seed"] = seed
    raw["training"]["seed"] = seed
    output_root = protocol.get("output_root", "outputs")
    raw["training"]["output_dir"] = f"{output_root}/{experiment}/seed-{seed}"
    return config_from_dict(raw)


def iter_protocol(path: str | Path) -> Iterator[tuple[str, int, ExperimentConfig]]:
    protocol = load_protocol(path)
    for experiment in protocol["experiments"]:
        for seed in protocol["seeds"]:
            yield experiment, int(seed), resolve_experiment(protocol, experiment, int(seed))


def protocol_summary(path: str | Path) -> dict[str, Any]:
    runs = list(iter_protocol(path))
    return {
        "protocol": str(path),
        "experiments": sorted({name for name, _, _ in runs}),
        "seeds": sorted({seed for _, seed, _ in runs}),
        "total_runs": len(runs),
        "resolved_configs_valid": len(runs),
        "orientation": asdict(runs[0][2].data) if runs else None,
    }
