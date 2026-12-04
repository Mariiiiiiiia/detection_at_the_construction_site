"""YAML configs -> FusionConfig."""
from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import yaml

from .fusion.joint import FusionConfig


def load_yaml(path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def fusion_config(d: dict) -> FusionConfig:
    names = {f.name for f in fields(FusionConfig)}
    unknown = set(d) - names
    if unknown:
        raise ValueError(f"unknown fusion options: {sorted(unknown)}")
    return FusionConfig(**d)


def load_fusion_config(path) -> FusionConfig:
    return fusion_config(load_yaml(path).get("fusion", {}))
