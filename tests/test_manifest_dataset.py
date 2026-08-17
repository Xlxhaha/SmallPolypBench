import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image


class ManifestDatasetTest(unittest.TestCase):
    def test_manifest_loads_paths_and_metadata(self):
        from smallpolyp.data.manifest import ManifestPolypDataset

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "image.png"
            mask_path = root / "mask.png"
            Image.fromarray(np.full((12, 16, 3), 127, dtype=np.uint8)).save(image_path)
            mask = np.zeros((12, 16), dtype=np.uint8)
            mask[3:7, 5:9] = 255
            Image.fromarray(mask).save(mask_path)
            manifest = root / "split.csv"
            with manifest.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=("dataset", "sample_id", "image_path", "mask_path"),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "dataset": "example",
                        "sample_id": "example/1",
                        "image_path": image_path,
                        "mask_path": mask_path,
                    }
                )

            dataset = ManifestPolypDataset(
                split="val", manifest_path=str(manifest), image_size=(8, 10), max_samples=1
            )
            sample = dataset[0]
            self.assertEqual(tuple(sample["image"].shape), (3, 8, 10))
            self.assertEqual(tuple(sample["mask"].shape), (1, 8, 10))
            self.assertEqual(sample["id"], "example/1")
            self.assertEqual(sample["metadata"]["dataset"], "example")
            self.assertEqual(sample["metadata"]["original_size"], (16, 12))


if __name__ == "__main__":
    unittest.main()
