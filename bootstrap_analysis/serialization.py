"""Serialization helpers for bootstrap data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bootstrap_analysis.bootstrap import BootstrapData
from bootstrap_analysis.data_sets import BootstrapDataSet


def save_bootstrap_data(path: str | Path, data: BootstrapData) -> None:
    metadata = {
        "bin_size": data.bin_size,
        "sample_set_ids": data.sample_set_ids,
    }
    np.savez(
        path,
        mean=np.asarray(data.mean),
        bootstrap_samples=data.bootstrap_samples,
        metadata=json.dumps(metadata),
    )


def load_bootstrap_data(path: str | Path) -> BootstrapData:
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
        return BootstrapData(
            archive["mean"],
            archive["bootstrap_samples"],
            metadata["bin_size"],
            tuple(metadata["sample_set_ids"]),
        )


def save_bootstrap_data_set(path: str | Path, data_set: BootstrapDataSet) -> None:
    metadata = {
        "coordinates": [_encode_key(key) for key in data_set.keys()],
        "points": [
            {
                "bin_size": value.bin_size,
                "sample_set_ids": value.sample_set_ids,
            }
            for value in data_set.values()
        ],
    }
    np.savez(
        path,
        means=data_set.means,
        bootstrap_samples=data_set.bootstrap_sample_matrix,
        metadata=json.dumps(metadata),
    )


def load_bootstrap_data_set(path: str | Path) -> BootstrapDataSet:
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
        means = archive["means"]
        bootstrap_sample_matrix = archive["bootstrap_samples"]
        data = {}
        for index, encoded_coordinate in enumerate(metadata["coordinates"]):
            point_metadata = metadata["points"][index]
            data[_decode_key(encoded_coordinate)] = BootstrapData(
                means[index],
                bootstrap_sample_matrix[:, index],
                point_metadata["bin_size"],
                tuple(point_metadata["sample_set_ids"]),
            )
        return BootstrapDataSet(data)


def _encode_key(key: object) -> dict[str, object]:
    if isinstance(key, bool):
        raise TypeError("boolean coordinates are not supported for serialization.")
    if isinstance(key, int):
        return {"type": "int", "value": key}
    if isinstance(key, float):
        return {"type": "float", "value": key}
    if isinstance(key, str):
        return {"type": "str", "value": key}
    raise TypeError("only int, float, and str coordinates can be serialized.")


def _decode_key(encoded_key: dict[str, object]) -> object:
    key_type = encoded_key["type"]
    value = encoded_key["value"]
    if key_type == "int":
        return int(value)
    if key_type == "float":
        return float(value)
    if key_type == "str":
        return str(value)
    raise ValueError(f"Unknown coordinate type: {key_type!r}.")
