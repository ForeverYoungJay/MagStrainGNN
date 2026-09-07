from __future__ import annotations

import argparse

from .audit import audit_dataset, format_audit
from .config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(prog="fcda-gat")
    subparsers = parser.add_subparsers(dest="command", required=True)
    audit_parser = subparsers.add_parser("audit", help="Validate raw files without training")
    audit_parser.add_argument("--data-root", default="data")
    train_parser = subparsers.add_parser("train", help="Run an explicitly requested training job")
    train_parser.add_argument("--config", default="configs/default.json")
    plan_parser = subparsers.add_parser("plan", help="Validate and summarize an experiment protocol")
    plan_parser.add_argument("--protocol", default="configs/protocol.json")
    one_parser = subparsers.add_parser("train-one", help="Train one explicitly selected protocol run")
    one_parser.add_argument("--protocol", default="configs/protocol.json")
    one_parser.add_argument("--experiment", required=True)
    one_parser.add_argument("--seed", required=True, type=int)
    summary_parser = subparsers.add_parser("summarize", help="Aggregate completed protocol runs")
    summary_parser.add_argument("--protocol", default="configs/protocol.json")
    args = parser.parse_args()
    if args.command == "audit":
        print(format_audit(audit_dataset(args.data_root)))
    elif args.command == "train":
        from .train import train_experiment
        checkpoint = train_experiment(load_config(args.config))
        print(f"best checkpoint: {checkpoint}")
    elif args.command == "plan":
        import json
        from .protocol import protocol_summary
        print(json.dumps(protocol_summary(args.protocol), ensure_ascii=False, indent=2))
    elif args.command == "train-one":
        from .protocol import load_protocol, resolve_experiment
        from .train import train_experiment
        protocol = load_protocol(args.protocol)
        checkpoint = train_experiment(resolve_experiment(protocol, args.experiment, args.seed))
        print(f"best checkpoint: {checkpoint}")
    elif args.command == "summarize":
        import json
        from .results import summarize_protocol
        print(json.dumps(summarize_protocol(args.protocol), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
