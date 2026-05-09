"""Unified model registry for easy model creation."""
from src.models.resnet import MODEL_REGISTRY as RESNET_REGISTRY
from src.models.wrn import MODEL_REGISTRY as WRN_REGISTRY

MODEL_REGISTRY = {}
MODEL_REGISTRY.update(RESNET_REGISTRY)
MODEL_REGISTRY.update(WRN_REGISTRY)


def create_model(name, num_classes=100):
    """Create a model by name.

    Args:
        name: One of: resnet18, resnet50, wrn16_2, wrn40_2
        num_classes: Number of output classes (default 100 for CIFAR-100)
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {name}. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name](num_classes=num_classes)
