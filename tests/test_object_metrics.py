import unittest

import torch

from smallpolyp.metrics.segmentation import DEFAULT_SIZE_BINS, SegmentationMetrics, size_group


class ObjectMetricsTest(unittest.TestCase):
    def test_two_gt_objects_and_one_detection(self):
        targets = torch.zeros((1, 1, 32, 32))
        targets[0, 0, 2:4, 2:4] = 1.0      # 4 px: tiny and small (<5%)
        targets[0, 0, 12:20, 12:20] = 1.0  # 64 px: medium (5%-15%)
        probabilities = torch.full_like(targets, 0.01)
        probabilities[0, 0, 2:4, 2:4] = 0.99
        logits = torch.logit(probabilities)

        metrics = SegmentationMetrics(
            threshold=0.5,
            detection_iou=0.1,
            min_gt_area=1,
            min_prediction_area=1,
        )
        metrics.update(
            logits,
            targets,
            metadata=[{"dataset": "toy"}],
            sample_ids=["toy/1"],
        )
        result = metrics.compute()
        self.assertEqual(result["object/overall/gt_count"], 2.0)
        self.assertEqual(result["object/overall/tp"], 1.0)
        self.assertAlmostEqual(result["object/overall/recall"], 0.5)
        self.assertEqual(result["size/small/count"], 1.0)
        self.assertEqual(result["size/small/recall"], 1.0)
        self.assertEqual(result["size/medium/count"], 1.0)
        self.assertEqual(result["size/medium/recall"], 0.0)
        self.assertAlmostEqual(result["size/small/dice"], 1.0)
        self.assertEqual(result["size/tiny/count"], 1.0)
        self.assertEqual(result["size/tiny/recall"], 1.0)
        self.assertEqual(result["size/non_small/count"], 1.0)
        self.assertEqual(result["size/non_small/recall"], 0.0)
        self.assertEqual(result["size/non_small/dice"], 0.0)
        self.assertEqual(result["dataset/toy/object/overall/recall"], 0.5)

    def test_primary_size_boundaries_are_half_open(self):
        self.assertEqual(size_group(0.049999, DEFAULT_SIZE_BINS), "small")
        self.assertEqual(size_group(0.05, DEFAULT_SIZE_BINS), "medium")
        self.assertEqual(size_group(0.149999, DEFAULT_SIZE_BINS), "medium")
        self.assertEqual(size_group(0.15, DEFAULT_SIZE_BINS), "large")


if __name__ == "__main__":
    unittest.main()
