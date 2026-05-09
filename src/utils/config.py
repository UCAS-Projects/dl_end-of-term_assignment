"""Configuration loading utilities."""
import yaml
from pathlib import Path


def load_config(config_path):
    """Load YAML config file."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def save_config(config, save_path):
    """Save config dict to YAML file."""
    with open(save_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
