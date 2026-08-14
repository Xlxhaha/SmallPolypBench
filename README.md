# SmallPolypBench

A minimal, extensible PyTorch framework for small-polyp segmentation research.

The first version intentionally keeps the training loop small. Datasets, models,
losses and complete training algorithms are independent registered components, so
adding a component does not require editing `train.py`, `evaluate.py`, `Trainer`,
or `Evaluator`.

## Features

- Registry-based datasets, models, losses and algorithms
- Automatic discovery of modules placed in the built-in component packages
- Optional external plugins loaded from YAML
- Shared `SegmentationBatch` interface
- Algorithm-independent training and evaluation engines
- Dice, IoU, precision and recall split by polyp area
- Separate false-positive reporting on empty masks
- Synthetic dataset and tiny U-Net for end-to-end smoke testing
- Image-folder/mask-folder dataset for real data
- YAML configuration with command-line overrides

## Project layout

```text
SmallPolypBench/
├── configs/experiment/       # Reproducible experiment definitions
├── smallpolyp/
│   ├── algorithms/           # Complete training strategies
│   ├── data/                 # Dataset implementations and loaders
│   ├── engine/               # Generic Trainer and Evaluator
│   ├── losses/               # Loss functions
│   ├── metrics/              # Size-aware metrics
│   ├── models/               # Segmentation networks
│   ├── config.py
│   ├── discovery.py
│   └── registry.py
├── templates/                # Copyable extension templates
├── tests/
├── train.py
└── evaluate.py
```

## Quick start

Create an environment and install the project:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Run the included synthetic experiment:

```bash
python train.py --config configs/experiment/toy_baseline.yaml
```

Evaluate its best checkpoint:

```bash
python evaluate.py \
  --config configs/experiment/toy_baseline.yaml \
  --checkpoint outputs/toy_baseline/best.pt \
  --split test
```

Override configuration without creating another YAML file:

```bash
python train.py \
  --config configs/experiment/toy_baseline.yaml \
  --set trainer.epochs=1 \
  --set data.loader.batch_size=2
```

List discovered components:

```bash
python tools/list_components.py
```

## Use a real folder dataset

The built-in `folder` dataset matches images and masks by filename stem:

```text
data/Kvasir-SEG/
├── train/
│   ├── images/abc.jpg
│   └── masks/abc.png
├── val/
│   ├── images/def.jpg
│   └── masks/def.png
└── test/
    ├── images/ghi.jpg
    └── masks/ghi.png
```

Edit the paths in `configs/experiment/folder_baseline.yaml`, then run:

```bash
python train.py --config configs/experiment/folder_baseline.yaml
```

## Add a dataset

Copy `templates/dataset_template.py` into `smallpolyp/data/my_dataset.py` and
register the class:

```python
from torch.utils.data import Dataset

from smallpolyp.registry import DATASETS


@DATASETS.register("kvasir_seg")
class KvasirSegDataset(Dataset):
    def __init__(self, split: str, root: str, image_size=(352, 352)):
        self.split = split
        self.root = root
        self.samples = build_sample_list(root, split)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image, mask, sample_id = load_sample(self.samples[index])
        return {
            "image": image,       # float tensor [C, H, W]
            "mask": mask,         # binary float tensor [1, H, W]
            "id": sample_id,
            "metadata": {"dataset": "kvasir_seg", "split": self.split},
        }
```

Because `smallpolyp.data` is automatically discovered, nothing else needs to be
imported or edited. Select it in YAML:

```yaml
data:
  name: kvasir_seg
  common:
    root: data/Kvasir-SEG
    image_size: [352, 352]
  train: {}
  val: {}
  test: {}
```

## Add an algorithm

An algorithm owns any models, losses, optimizers, schedulers, and training rules
that it needs. Copy `templates/algorithm_template.py` into
`smallpolyp/algorithms/my_algorithm.py`:

```python
from smallpolyp.algorithms.base import BaseAlgorithm
from smallpolyp.registry import ALGORITHMS


@ALGORITHMS.register("boundary_aware")
class BoundaryAwareAlgorithm(BaseAlgorithm):
    @classmethod
    def from_config(cls, config, device):
        return cls(...)  # build model, losses and optimizer

    def train_step(self, batch):
        # update parameters and return scalar logs
        return {"loss": loss.item(), "boundary_loss": boundary_loss.item()}

    def predict(self, batch):
        # return logits [B, 1, H, W]
        return logits

    def train_mode(self): ...
    def eval_mode(self): ...
    def state_dict(self): ...
    def load_state_dict(self, state, strict=True): ...
```

Select it without changing the engine:

```yaml
algorithm:
  name: boundary_aware
  model:
    name: tiny_unet
  boundary_weight: 0.2
```

## External plugins

Components do not have to live in this repository. Put an importable module in
another package and list it in YAML:

```yaml
plugins:
  - my_research.datasets.polypgen
  - my_research.algorithms.scale_consistency
```

Importing these modules executes their registration decorators. This is useful
when several repositories share the same benchmark engine.

## Extension contracts

| Component | Required behavior |
| --- | --- |
| Dataset | Return `image`, `mask`, `id`, and optional `metadata` |
| Model | Accept `[B,C,H,W]`; return binary logits `[B,1,H,W]` |
| Loss | Accept `(logits, masks)` and return a scalar tensor |
| Algorithm | Implement `BaseAlgorithm` |

The evaluator intentionally receives logits and ground truth independently of
the algorithm. This keeps evaluation consistent across new methods.

## Tests

```bash
python -m pytest
```

The test suite checks the registry, configuration system, and one-epoch
end-to-end training. GitHub Actions runs the same tests and synthetic training
on every push and pull request.

## License

MIT. The component-based design is inspired by benchmark libraries such as
[TTAB](https://github.com/LINs-lab/ttab); this implementation is independent.
