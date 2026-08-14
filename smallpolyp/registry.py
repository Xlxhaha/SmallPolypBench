"""Component registries used by datasets, models, losses and algorithms."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, Generic, TypeVar


T = TypeVar("T")


class Registry(Generic[T]):
    """A small registry with helpful duplicate and lookup errors."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._items: dict[str, T] = {}

    def register(self, name: str | None = None) -> Callable[[T], T]:
        """Register a component, normally used as a decorator."""

        def decorator(item: T) -> T:
            key = (name or getattr(item, "__name__", "")).strip().lower()
            if not key:
                raise ValueError(f"Cannot register an unnamed item in {self.name}.")
            if key in self._items:
                raise KeyError(f"'{key}' is already registered in {self.name}.")
            self._items[key] = item
            return item

        return decorator

    def get(self, name: str) -> T:
        key = name.strip().lower()
        try:
            return self._items[key]
        except KeyError as exc:
            choices = ", ".join(self.names()) or "<empty>"
            raise KeyError(
                f"Unknown {self.name} '{name}'. Available: {choices}."
            ) from exc

    def build(self, name: str, *args: Any, **kwargs: Any) -> Any:
        factory = self.get(name)
        if not callable(factory):
            raise TypeError(f"Registered {self.name} '{name}' is not callable.")
        return factory(*args, **kwargs)

    def names(self) -> list[str]:
        return sorted(self._items)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name.lower() in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())

    def __len__(self) -> int:
        return len(self._items)


DATASETS: Registry[Any] = Registry("dataset")
MODELS: Registry[Any] = Registry("model")
LOSSES: Registry[Any] = Registry("loss")
ALGORITHMS: Registry[Any] = Registry("algorithm")
