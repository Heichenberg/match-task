from __future__ import annotations

from typing import Any, Callable, Dict, Type

from .base import MatcherBase

MODEL_REGISTRY: Dict[str, Type[MatcherBase]] = {}


def register_model(name: str) -> Callable[[Type[MatcherBase]], Type[MatcherBase]]:
    def decorator(cls: Type[MatcherBase]) -> Type[MatcherBase]:
        if name in MODEL_REGISTRY:
            raise ValueError(f"A matcher is already registered under name '{name}'")
        MODEL_REGISTRY[name] = cls
        return cls

    return decorator


def create_matcher(name: str, config: Dict[str, Any], weights: str | None = None) -> MatcherBase:
    if name not in MODEL_REGISTRY:
        raise KeyError(f"No matcher registered under '{name}'. Available models: {list(MODEL_REGISTRY)}")
    matcher_cls = MODEL_REGISTRY[name]
    matcher = matcher_cls()
    matcher.load(config, weights)
    return matcher


def list_models() -> list[str]:
    return list(MODEL_REGISTRY.keys())


# Register built-in matchers when this module is imported.
try:
    from importlib import import_module

    import_module("matching.models.dummy")
    import_module("matching.models.eloftr")
    import_module("matching.models.lightglue")
except Exception:
    pass
