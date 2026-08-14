"""Copy this file into smallpolyp/algorithms/ and implement the interface."""

from smallpolyp.algorithms.base import BaseAlgorithm
from smallpolyp.registry import ALGORITHMS


@ALGORITHMS.register("my_algorithm")
class MyAlgorithm(BaseAlgorithm):
    @classmethod
    def from_config(cls, config, device):
        # Build models, losses and optimizers here.
        return cls()

    def train_step(self, batch):
        raise NotImplementedError

    def predict(self, batch):
        raise NotImplementedError

    def train_mode(self):
        raise NotImplementedError

    def eval_mode(self):
        raise NotImplementedError

    def state_dict(self):
        raise NotImplementedError

    def load_state_dict(self, state, strict=True):
        raise NotImplementedError
