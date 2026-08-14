"""Copy this file into smallpolyp/data/ and implement the marked methods."""

from torch.utils.data import Dataset

from smallpolyp.registry import DATASETS


@DATASETS.register("my_dataset")
class MyDataset(Dataset):
    def __init__(self, split: str, root: str, **kwargs):
        self.split = split
        self.root = root
        # Build self.samples here.
        self.samples = []

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        # Return image [C,H,W], binary mask [1,H,W], id, and optional metadata.
        raise NotImplementedError
        return {
            "image": image,
            "mask": mask,
            "id": sample_id,
            "metadata": {"dataset": "my_dataset", "split": self.split},
        }
