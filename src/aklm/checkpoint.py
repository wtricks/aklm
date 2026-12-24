"""Versioned, non-pickle model weight checkpoints."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from aklm.config import ModelConfig
from aklm.model.gpt import GPT

SCHEMA_VERSION = 1


def save_model(model: GPT, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = json.dumps({"version": SCHEMA_VERSION, "config": asdict(model.config)})
    arrays = {name: parameter.value for name, parameter in model.named_parameters()}
    with path.open("wb") as stream:
        np.savez_compressed(stream, metadata=np.array(metadata), **arrays)


def load_model(path: Path) -> GPT:
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        if metadata["version"] != SCHEMA_VERSION:
            raise ValueError("Unsupported checkpoint schema.")
        model = GPT(ModelConfig(**metadata["config"]))
        parameters = dict(model.named_parameters())
        if set(archive.files) != {"metadata", *parameters}:
            raise ValueError("Checkpoint parameters do not match the architecture.")
        for name, parameter in parameters.items():
            value = archive[name]
            if value.shape != parameter.value.shape or value.dtype != parameter.value.dtype:
                raise ValueError(f"Invalid checkpoint parameter: {name}")
            if not np.isfinite(value).all():
                raise ValueError(f"Non-finite checkpoint parameter: {name}")
            parameter.value[...] = value
        return model
