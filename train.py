"""Train an algorithm from a YAML experiment configuration."""

from __future__ import annotations

import argparse
import json

from smallpolyp.algorithms.builder import build_algorithm
from smallpolyp.config import apply_overrides, load_config, require_sections
from smallpolyp.data.builder import build_dataloader
from smallpolyp.discovery import discover_components
from smallpolyp.engine.trainer import Trainer
from smallpolyp.utils.runtime import configure_logging, resolve_device, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to a YAML config.")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a dotted config value; may be repeated.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = apply_overrides(load_config(args.config), args.set)
    require_sections(config, "data", "algorithm", "trainer")
    configure_logging(str(config.get("log_level", "INFO")))
    seed_everything(int(config.get("seed", 42)))
    discover_components(config.get("plugins", []))

    device = resolve_device(str(config.get("device", "auto")))
    train_loader = build_dataloader(config["data"], "train")
    validation_loader = build_dataloader(config["data"], "val")
    algorithm = build_algorithm(config["algorithm"], device=device)
    trainer = Trainer(algorithm, config["trainer"], full_config=config)
    metrics = trainer.fit(train_loader, validation_loader)
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
