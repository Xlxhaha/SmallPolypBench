import unittest

import torch
from torch import nn

from smallpolyp.algorithms.deep_supervised import DeepSupervisedSegmentation
from smallpolyp.algorithms.model_output import normalize_model_output
from smallpolyp.discovery import discover_components
from smallpolyp.registry import LOSSES, MODELS


class TwoOutputModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.head1 = nn.Conv2d(3, 1, 1)
        self.head2 = nn.Conv2d(3, 1, 1)

    def forward(self, images):
        return self.head1(images), self.head2(images)


class BaselineComponentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        discover_components()

    def test_unet_preserves_spatial_shape(self):
        model = MODELS.build("unet", base_channels=2)
        output = model(torch.randn(2, 3, 64, 80))
        self.assertEqual(tuple(output.shape), (2, 1, 64, 80))

    def test_structure_loss_backward(self):
        loss_fn = LOSSES.build("structure")
        logits = torch.randn(2, 1, 32, 32, requires_grad=True)
        targets = (torch.rand(2, 1, 32, 32) > 0.7).float()
        loss = loss_fn(logits, targets)
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(loss))

    def test_tuple_output_selection(self):
        first = torch.ones(1, 1, 8, 8)
        second = torch.full_like(first, 2.0)
        logits, supervised = normalize_model_output(
            (first, second), {"inference": "sum", "loss_indices": "all"}
        )
        self.assertTrue(torch.equal(logits, torch.full_like(first, 3.0)))
        self.assertEqual(len(supervised), 2)

    def test_deep_supervised_train_and_predict(self):
        model = TwoOutputModel()
        algorithm = DeepSupervisedSegmentation(
            model=model,
            loss=LOSSES.build("structure"),
            optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
            device=torch.device("cpu"),
            output_config={"inference": "first", "loss_indices": "all"},
            scale_rates=(1.0,),
            scale_stride=8,
            gradient_clip=0.5,
        )
        from smallpolyp.data.base import SegmentationBatch

        batch = SegmentationBatch(
            images=torch.randn(2, 3, 32, 32),
            masks=(torch.rand(2, 1, 32, 32) > 0.8).float(),
            sample_ids=["a", "b"],
            metadata=[{}, {}],
        )
        metrics = algorithm.train_step(batch)
        self.assertGreater(metrics["loss"], 0.0)
        self.assertEqual(tuple(algorithm.predict(batch).shape), (2, 1, 32, 32))


if __name__ == "__main__":
    unittest.main()
