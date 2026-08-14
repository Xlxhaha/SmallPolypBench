import importlib.util
import tempfile
import unittest


HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class TrainingSmokeTest(unittest.TestCase):
    def test_one_epoch_training(self):
        from smallpolyp.algorithms.builder import build_algorithm
        from smallpolyp.data.builder import build_dataloader
        from smallpolyp.discovery import discover_components
        from smallpolyp.engine.trainer import Trainer
        from smallpolyp.utils.runtime import resolve_device, seed_everything

        seed_everything(1)
        discover_components()
        with tempfile.TemporaryDirectory() as output_dir:
            config = {
                "data": {
                    "name": "toy",
                    "common": {"image_size": [32, 32], "min_radius": 2, "max_radius": 3},
                    "train": {"length": 4},
                    "val": {"length": 2},
                    "loader": {"batch_size": 2},
                },
                "algorithm": {
                    "name": "supervised",
                    "model": {"name": "tiny_unet", "base_channels": 2},
                    "loss": {"name": "bce_dice"},
                    "optimizer": {"name": "adam", "lr": 0.001},
                },
                "trainer": {"epochs": 1, "output_dir": output_dir},
                "metrics": {"threshold": 0.5},
            }
            device = resolve_device("cpu")
            algorithm = build_algorithm(config["algorithm"], device)
            trainer = Trainer(algorithm, config["trainer"], config)
            result = trainer.fit(
                build_dataloader(config["data"], "train"),
                build_dataloader(config["data"], "val"),
            )
            self.assertIn("overall/dice", result)


if __name__ == "__main__":
    unittest.main()
