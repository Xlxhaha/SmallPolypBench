import tempfile
import unittest
from pathlib import Path

import torch

from smallpolyp.algorithms.builder import build_algorithm
from smallpolyp.data.builder import build_dataloader
from smallpolyp.discovery import discover_components
from smallpolyp.engine.trainer import Trainer, load_checkpoint


def experiment_config(output_dir: str, epochs: int, validation_interval: int = 1):
    return {
        "data": {
            "name": "toy",
            "common": {"image_size": [16, 16], "min_radius": 1, "max_radius": 2},
            "train": {"length": 2},
            "val": {"length": 2},
            "loader": {"batch_size": 2},
        },
        "algorithm": {
            "name": "supervised",
            "model": {"name": "tiny_unet", "base_channels": 2},
            "loss": {"name": "bce_dice"},
            "optimizer": {"name": "adam", "lr": 0.001},
            "training": {"amp": True},
        },
        "trainer": {
            "epochs": epochs,
            "output_dir": output_dir,
            "validation_interval": validation_interval,
            "progress_bar": False,
        },
        "metrics": {"threshold": 0.5, "progress_bar": False},
    }


class TrainingControlTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        discover_components()

    def test_resume_restores_and_continues_at_next_epoch(self):
        with tempfile.TemporaryDirectory() as output_dir:
            first = experiment_config(output_dir, epochs=1)
            algorithm = build_algorithm(first["algorithm"], torch.device("cpu"))
            Trainer(algorithm, first["trainer"], first).fit(
                build_dataloader(first["data"], "train"),
                build_dataloader(first["data"], "val"),
            )

            checkpoint = load_checkpoint(Path(output_dir) / "last.pt")
            second = experiment_config(output_dir, epochs=2)
            resumed_algorithm = build_algorithm(second["algorithm"], torch.device("cpu"))
            resumed_algorithm.load_state_dict(checkpoint["algorithm"])
            trainer = Trainer(resumed_algorithm, second["trainer"], second)
            trainer.restore_state(checkpoint)
            trainer.fit(
                build_dataloader(second["data"], "train"),
                build_dataloader(second["data"], "val"),
                start_epoch=int(checkpoint["epoch"]) + 1,
            )

            resumed = load_checkpoint(Path(output_dir) / "last.pt")
            self.assertEqual(resumed["epoch"], 2)
            history = (Path(output_dir) / "history.jsonl").read_text().splitlines()
            self.assertEqual(len(history), 2)

    def test_final_mode_trains_without_validation(self):
        with tempfile.TemporaryDirectory() as output_dir:
            config = experiment_config(output_dir, epochs=1, validation_interval=0)
            algorithm = build_algorithm(config["algorithm"], torch.device("cpu"))
            result = Trainer(algorithm, config["trainer"], config).fit(
                build_dataloader(config["data"], "train"),
                validation_loader=None,
            )
            self.assertIn("train/loss", result)
            self.assertTrue((Path(output_dir) / "last.pt").is_file())
            self.assertFalse((Path(output_dir) / "best.pt").exists())


if __name__ == "__main__":
    unittest.main()
