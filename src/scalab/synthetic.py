"""Synthetic HW leakage for pipeline smoke tests, not hardware evidence."""

import numpy as np

from .aes import HW, SBOX
from .data import validate_dataset


def generate_dataset(seed: int = 42, n_per_batch: int = 256, length: int = 256) -> dict:
    """Return six deterministic independently simulated batches.

    train-0/train-1/val-0 use per-trace random keys. Each test batch has one
    fixed random key, different from the other test batches. Only byte zero
    leaks, via a Gaussian-shaped HW pulse. No encryption is executed and no
    ciphertexts are fabricated. ID256 CNN accuracy on this toy HW channel is
    not a scientific validation of real-world key recovery.
    """
    if not isinstance(n_per_batch, int) or n_per_batch < 2:
        raise ValueError("n_per_batch must be an integer >= 2")
    if not isinstance(length, int) or length < 32:
        raise ValueError("length must be an integer >= 32")
    rng = np.random.default_rng(seed)
    batches = ("train-0", "train-1", "val-0", "test-0", "test-1", "test-2")
    n = len(batches) * n_per_batch
    plaintexts = rng.integers(0, 256, (n, 16), dtype=np.uint8)
    keys = rng.integers(0, 256, (n, 16), dtype=np.uint8)
    test_keys = rng.integers(0, 256, (3, 16), dtype=np.uint8)
    # Guarantee distinct attacked key bytes without relying on random chance.
    test_keys[:, 0] = rng.choice(256, size=3, replace=False).astype(np.uint8)
    for index, fixed_key in enumerate(test_keys, start=3):
        keys[index * n_per_batch:(index + 1) * n_per_batch] = fixed_key
    leakage = HW[SBOX[plaintexts[:, 0] ^ keys[:, 0]]].astype(np.float32) - 4
    t = np.arange(length, dtype=np.float64)
    traces = rng.normal(0, 0.7, (n, length))
    for index in range(len(batches)):
        rows = slice(index * n_per_batch, (index + 1) * n_per_batch)
        center = length * 0.38 + rng.uniform(-0.6, 0.6)
        pulse = np.exp(-0.5 * ((t - center) / 2.5) ** 2)
        gain, offset = rng.uniform(0.95, 1.05), rng.normal(0, 0.08)
        traces[rows] += gain * leakage[rows, None] * pulse[None, :] + offset
    data = {
        "traces": traces.astype(np.float32),
        "plaintexts": plaintexts,
        "keys": keys,
        "batch_ids": np.repeat(np.asarray(batches), n_per_batch),
        "valid_lengths": np.full(n, length, dtype=np.int64),
        "sample_interval_ns": np.asarray(8.0, dtype=np.float64),
        "synthetic": np.asarray(True),
        "data_source": np.asarray("synthetic"),
        "description": np.asarray("Toy first-round byte-0 HW leakage; no hardware acquisition or AES encryption"),
    }
    validate_dataset(data)
    return data
