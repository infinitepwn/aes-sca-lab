"""First-round AES byte-wise CPA and single-bit difference-of-means DPA."""

import numpy as np

from .aes import HW, SBOX


def _inputs(traces: np.ndarray, plaintexts: np.ndarray, byte: int):
    x = np.asarray(traces, dtype=np.float64)
    p = np.asarray(plaintexts)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError("Attack requires finite traces with shape (N>=2, L>=1)")
    if p.shape != (len(x), 16) or p.dtype != np.uint8:
        raise ValueError("plaintexts must be uint8 with shape (N, 16)")
    if not isinstance(byte, (int, np.integer)) or not 0 <= byte < 16:
        raise ValueError("byte must be an integer in [0, 15]")
    intermediate = SBOX[p[:, byte, None] ^ np.arange(256, dtype=np.uint8)[None, :]]
    return x, intermediate


def cpa_scores(traces: np.ndarray, plaintexts: np.ndarray, byte: int = 0) -> np.ndarray:
    """Score 256 key-byte hypotheses by maximum absolute Pearson correlation.

    Hypothesis h_i(k)=HW(SBOX[p_i[byte] XOR k]). Constant features contribute
    zero rather than NaN. All rows must correspond to the same unknown key.
    """
    x, intermediate = _inputs(traces, plaintexts, byte)
    h = HW[intermediate].astype(np.float64)
    x = x - x.mean(axis=0)
    h = h - h.mean(axis=0)
    denominator = np.sqrt(np.sum(h * h, axis=0)[:, None] * np.sum(x * x, axis=0)[None, :])
    numerator = h.T @ x
    correlation = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    return np.max(np.abs(correlation), axis=1)


def dpa_scores(
    traces: np.ndarray, plaintexts: np.ndarray, byte: int = 0, bit: int = 0
) -> np.ndarray:
    """Score hypotheses by max |mean(group1)-mean(group0)| for one S-box bit.

    Empty groups receive score zero. Bit 0 is the least significant bit.
    Select the bit using training/validation evidence, never final test ranks.
    """
    if not isinstance(bit, (int, np.integer)) or not 0 <= bit < 8:
        raise ValueError("bit must be an integer in [0, 7]")
    x, intermediate = _inputs(traces, plaintexts, byte)
    group = ((intermediate >> bit) & 1).astype(np.float64)
    count1 = group.sum(axis=0)
    count0 = len(x) - count1
    sums1 = group.T @ x
    sums0 = x.sum(axis=0)[None, :] - sums1
    mean1 = np.divide(sums1, count1[:, None], out=np.zeros_like(sums1), where=count1[:, None] > 0)
    mean0 = np.divide(sums0, count0[:, None], out=np.zeros_like(sums0), where=count0[:, None] > 0)
    scores = np.max(np.abs(mean1 - mean0), axis=1)
    scores[(count1 == 0) | (count0 == 0)] = 0
    return scores
