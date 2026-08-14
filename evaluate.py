"""Evaluate a checkpoint using the same dataset and algorithm interfaces."""

from __future__ import annotations

import argparse
import json

from smallpolyp.algorithms.builder import build_algorithm
from smallpolyp.config import apply_overrides, load_config, require_sections
from smallpolyp.data.builder import build_dataloader
from smallpolyp.discovery import discover_components
from smallpolyp.engine.evaluator import evaluate
from smallpolyp.engine.trainer import load_checkpoint
from smallpolyp.utils.runtime import configure_logging, resolve_device, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to a YAML config.")
    parser.add_argument("--checkpoint", required=True, help="Path to a .pt checkpoint.")
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = apply_overrides(load_config(args.config), args.set)
    require_sections(config, "data", "algorithm")
    configure_logging(str(config.get("log_level", "INFO")))
    seed_everything(int(config.get("seed", 42)))
    discover_components(config.get("plugins", []))

    device = resolve_device(str(config.get("device", "auto")))
    dataloader = build_dataloader(config["data"], args.split)
    algorithm = build_algorithm(config["algorithm"], device=device)
    checkpoint = load_checkpoint(args.checkpoint, map_location=device)
    algorithm.load_state_dict(checkpoint["algorithm"])
    metrics = evaluate(algorithm, dataloader, metric_config=config.get("metrics", {}))
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
