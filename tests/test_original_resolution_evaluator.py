import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from smallpolyp.data.base import SegmentationBatch
from smallpolyp.engine.evaluator import evaluate


class EmptyAlgorithm:
    def eval_mode(self):
        pass

    def predict(self, batch):
        return torch.full_like(batch.masks, -10.0)


class OriginalResolutionEvaluatorTest(unittest.TestCase):
    def test_original_mask_defines_object_size(self):
        with tempfile.TemporaryDirectory() as directory:
            mask_path = Path(directory) / "mask.png"
            mask = np.zeros((20, 30), dtype=np.uint8)
            mask[2:4, 3:5] = 255  # 4 / 600 pixels: tiny and small
            Image.fromarray(mask).save(mask_path)

            batch = SegmentationBatch(
                images=torch.zeros((1, 3, 8, 8)),
                masks=torch.zeros((1, 1, 8, 8)),
                sample_ids=["example/1"],
                metadata=[{"dataset": "example", "mask_path": str(mask_path)}],
            )
            result = evaluate(
                EmptyAlgorithm(),
                [batch],
                metric_config={
                    "original_resolution": True,
                    "min_gt_area": 1,
                    "min_prediction_area": 1,
                },
            )
            self.assertEqual(result["size/small/count"], 1.0)
            self.assertEqual(result["size/small/recall"], 0.0)
            self.assertEqual(result["size/tiny/count"], 1.0)


if __name__ == "__main__":
    unittest.main()
