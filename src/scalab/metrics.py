"""Key-byte rank metrics; rank zero means a unique best hypothesis."""

import numpy as np

from .aes import SBOX


def _key_byte(true_key: int) -> int:
    if not isinstance(true_key, (int, np.integer)) or not 0 <= true_key < 256:
        raise ValueError("true_key must be an integer byte")
    return int(true_key)


def key_rank(scores: np.ndarray, true_key: int) -> int:
    """Return zero-based pessimistic rank: ties are placed after all equals.

    Higher scores are better. All-equal scores yield rank 255, never success.
    """
    true_key = _key_byte(true_key)
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (256,) or not np.isfinite(scores).all():
        raise ValueError("scores must be 256 finite values")
    return int(np.count_nonzero(scores >= scores[true_key]) - 1)


def rank_curve(
    log_probs: np.ndarray, plaintexts: np.ndarray, true_key: int, byte: int = 0
) -> np.ndarray:
    """Accumulate ID256 log probabilities into 256 key scores.

    The caller supplies log P(SBOX[p XOR k] | trace), in acquisition/attack
    order. The attack group must use one fixed key. This routine does not apply
    HW-class priors and is intentionally only for 256 S-box identity classes.
    """
    true_key = _key_byte(true_key)
    lp, p = np.asarray(log_probs, dtype=np.float64), np.asarray(plaintexts)
    if lp.ndim != 2 or lp.shape[0] == 0 or lp.shape[1] != 256 or not np.isfinite(lp).all():
        raise ValueError("log_probs must be a nonempty finite (N, 256) array")
    if p.shape != (len(lp), 16) or p.dtype != np.uint8:
        raise ValueError("plaintexts must be uint8 with shape (N, 16)")
    if not isinstance(byte, (int, np.integer)) or not 0 <= byte < 16:
        raise ValueError("byte must be an integer in [0, 15]")
    labels = SBOX[p[:, byte, None] ^ np.arange(256, dtype=np.uint8)[None, :]]
    scores = np.cumsum(np.take_along_axis(lp, labels, axis=1), axis=0)
    return (np.count_nonzero(scores >= scores[:, true_key, None], axis=1) - 1).astype(np.int64)


def summarize_ranks(rank_curves: np.ndarray) -> dict:
    """Summarize repeated prefix curves using GE and SR@1.

    n95 is the first 1-based prefix length where SR >= .95 and remains so at
    all later measured lengths; None means the budget did not attain this.
    Random reorderings of one dataset are not independent acquisition trials.
    """
    ranks = np.asarray(rank_curves)
    if ranks.ndim != 2 or not all(ranks.shape) or ranks.dtype.kind not in "iu":
        raise ValueError("rank_curves must be a nonempty integer (repeats, traces) array")
    if np.any(ranks < 0) or np.any(ranks > 255):
        raise ValueError("Key-byte ranks must lie in [0, 255]")
    ge = ranks.mean(axis=0)
    sr = np.mean(ranks == 0, axis=0)
    stable = np.logical_and.accumulate((sr >= 0.95)[::-1])[::-1]
    positions = np.flatnonzero(stable)
    return {
        "ge": ge.tolist(),
        "sr": sr.tolist(),
        "n95": int(positions[0] + 1) if len(positions) else None,
        "repeats": int(ranks.shape[0]),
        "max_traces": int(ranks.shape[1]),
    }
