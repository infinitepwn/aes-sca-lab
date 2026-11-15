"""Strict NPZ loading, independent-batch splitting, and train-fit scaling."""

from pathlib import Path
from collections.abc import Mapping, Sequence

import numpy as np

REQUIRED_FIELDS = {
    "traces", "plaintexts", "keys", "batch_ids", "valid_lengths", "sample_interval_ns"
}


def validate_dataset(data: Mapping[str, np.ndarray]) -> None:
    """Validate the canonical schema without silently coercing input data.

    The keys are ground truth for labels and evaluation, never model features.
    Trailing padding must be removed before statistical analysis; valid_lengths
    records its boundary and is checked here but does not perform cropping.
    """
    missing = REQUIRED_FIELDS - data.keys()
    if missing:
        raise ValueError(f"Missing dataset fields: {sorted(missing)}")
    traces = np.asarray(data["traces"])
    if traces.ndim != 2 or not all(traces.shape) or traces.dtype != np.float32:
        raise ValueError("traces must be a nonempty float32 array of shape (N, L)")
    n, length = traces.shape
    if not np.isfinite(traces).all():
        raise ValueError("traces must contain only finite values")
    for name in ("plaintexts", "keys", "ciphertexts"):
        if name not in data:
            continue
        values = np.asarray(data[name])
        if values.shape != (n, 16) or values.dtype != np.uint8:
            raise ValueError(f"{name} must be uint8 with shape (N, 16)")
    ids = np.asarray(data["batch_ids"])
    if ids.shape != (n,) or ids.dtype.kind != "U" or np.any(ids == ""):
        raise ValueError("batch_ids must be nonempty Unicode strings with shape (N,)")
    lengths = np.asarray(data["valid_lengths"])
    if lengths.shape != (n,) or lengths.dtype != np.int64:
        raise ValueError("valid_lengths must be int64 with shape (N,)")
    if np.any(lengths < 1) or np.any(lengths > length):
        raise ValueError("valid_lengths must lie in [1, L]")
    dt = np.asarray(data["sample_interval_ns"])
    if dt.ndim != 0 or dt.dtype.kind not in "fiu" or not np.isfinite(dt) or dt <= 0:
        raise ValueError("sample_interval_ns must be a finite positive numeric scalar")
    if "triggers" in data:
        trigger = np.asarray(data["triggers"])
        if trigger.shape != traces.shape or trigger.dtype.kind not in "fiub" or not np.isfinite(trigger).all():
            raise ValueError("triggers must be finite numeric values with the same shape as traces")
    for name, value in data.items():
        if np.asarray(value).dtype.hasobject:
            raise ValueError(f"Object arrays are not allowed: {name}")


def load_dataset(path: str | Path) -> dict[str, np.ndarray]:
    """Read an NPZ file without pickle and validate all loaded arrays."""
    with np.load(path, allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    validate_dataset(data)
    return data


def split_batches(
    data: Mapping[str, np.ndarray],
    train_batches: Sequence[str],
    val_batches: Sequence[str],
    test_batches: Sequence[str],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Partition by acquisition batch, rejecting overlap and omitted batches."""
    validate_dataset(data)
    groups = [set(group) for group in (train_batches, val_batches, test_batches)]
    if any(not group for group in groups):
        raise ValueError("Each of train/validation/test must contain at least one batch")
    if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Train/validation/test acquisition batches must be disjoint")
    existing = set(np.asarray(data["batch_ids"]).tolist())
    selected = set.union(*groups)
    if selected != existing:
        raise ValueError(
            f"Batch partition must cover the dataset exactly; missing={sorted(existing - selected)}, "
            f"unknown={sorted(selected - existing)}"
        )
    n = len(data["traces"])
    partitions = []
    for group in groups:
        mask = np.isin(data["batch_ids"], list(group))
        part = {}
        for name, value in data.items():
            array = np.asarray(value)
            # Standard fields are trace-indexed; scalar metadata remains scalar.
            part[name] = array[mask].copy() if array.ndim > 0 and array.shape[0] == n else array.copy()
        partitions.append(part)
    return tuple(partitions)


def _trace_matrix(traces: np.ndarray) -> np.ndarray:
    x = np.asarray(traces, dtype=np.float64)
    if x.ndim != 2 or not all(x.shape) or not np.isfinite(x).all():
        raise ValueError("traces must be a nonempty finite (N, L) array")
    return x


def fit_standardizer(traces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-sample means/stds on training traces only (population std)."""
    x = _trace_matrix(traces)
    mean, std = x.mean(axis=0), x.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def standardize(traces: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Apply frozen training statistics to any split."""
    x = _trace_matrix(traces)
    mean, std = np.asarray(mean), np.asarray(std)
    if mean.shape != (x.shape[1],) or std.shape != mean.shape:
        raise ValueError("Standardizer shape must match the trace sample dimension")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Standardizer must have finite mean and finite positive std")
    return ((x - mean) / std).astype(np.float32)
