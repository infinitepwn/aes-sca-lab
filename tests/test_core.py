import numpy as np
import pytest

from scalab.aes import HW, SBOX
from scalab.attacks import cpa_scores, dpa_scores
from scalab.data import fit_standardizer, load_dataset, split_batches, standardize, validate_dataset
from scalab.metrics import key_rank, rank_curve, summarize_ranks
from scalab.synthetic import generate_dataset


def test_aes_table_known_values_and_permutation():
    assert SBOX.dtype == np.uint8
    assert SBOX[[0x00, 0x53, 0xFF]].tolist() == [0x63, 0xED, 0x16]
    assert len(set(SBOX.tolist())) == 256
    assert HW[[0, 3, 0xFF]].tolist() == [0, 2, 8]


def test_synthetic_cpa_recovers_known_byte():
    data = generate_dataset(n_per_batch=256, length=64)
    for batch in ("test-0", "test-1", "test-2"):
        mask = data["batch_ids"] == batch
        assert len(np.unique(data["keys"][mask, 0])) == 1
        scores = cpa_scores(data["traces"][mask], data["plaintexts"][mask])
        assert key_rank(scores, int(data["keys"][mask][0, 0])) == 0


def test_single_bit_dpa_recovers_known_byte():
    rng = np.random.default_rng(19)
    p = rng.integers(0, 256, (4000, 16), dtype=np.uint8)
    bit = ((SBOX[p[:, 0] ^ 0x2B] >> 2) & 1).astype(float)
    traces = rng.normal(0, 0.1, (len(p), 2))
    traces[:, 0] += bit
    assert key_rank(dpa_scores(traces, p, bit=2), 0x2B) == 0


def test_degenerate_baselines_do_not_create_nan_or_fake_success():
    x = np.ones((10, 4), dtype=np.float32)
    p = np.zeros((10, 16), dtype=np.uint8)
    for attack in (cpa_scores, dpa_scores):
        scores = attack(x, p)
        assert np.all(scores == 0)
        assert key_rank(scores, 1) == 255


def test_rank_ties_are_conservative():
    scores = np.zeros(256)
    assert key_rank(scores, 12) == 255
    scores[12] = 1
    assert key_rank(scores, 12) == 0
    scores[4] = 1
    assert key_rank(scores, 12) == 1


def test_perfect_id_predictions_recover_key_and_uniform_predictions_do_not():
    rng = np.random.default_rng(4)
    p = rng.integers(0, 256, (20, 16), dtype=np.uint8)
    probs = np.full((len(p), 256), 0.01 / 255)
    probs[np.arange(len(p)), SBOX[p[:, 0] ^ 0x42]] = 0.99
    assert np.all(rank_curve(np.log(probs), p, 0x42) == 0)
    assert np.all(rank_curve(np.full_like(probs, -np.log(256)), p, 0x42) == 255)


def test_n95_requires_stability_and_handles_budget_censoring():
    curves = np.array([[1, 0, 2, 0], [1, 0, 0, 0]])
    metrics = summarize_ranks(curves)
    assert metrics["sr"] == [0, 1, 0.5, 1]
    assert metrics["ge"] == [1, 0, 1, 0]
    assert metrics["n95"] == 4
    assert summarize_ranks(np.ones((3, 10), dtype=int))["n95"] is None


def test_dataset_roundtrip_and_batch_isolation(tmp_path):
    data = generate_dataset(n_per_batch=8, length=32)
    path = tmp_path / "synthetic.npz"
    np.savez_compressed(path, **data)
    loaded = load_dataset(path)
    parts = split_batches(loaded, ["train-0", "train-1"], ["val-0"], ["test-0", "test-1", "test-2"])
    assert [len(part["traces"]) for part in parts] == [16, 8, 24]
    assert parts[0]["sample_interval_ns"].shape == ()
    assert not set(parts[0]["batch_ids"]) & set(parts[2]["batch_ids"])
    with pytest.raises(ValueError, match="disjoint"):
        split_batches(loaded, ["train-0"], ["train-0"], ["test-0"])
    with pytest.raises(ValueError, match="cover"):
        split_batches(loaded, ["train-0"], ["val-0"], ["test-0"])


def test_validation_rejects_malformed_lengths_and_unsafe_arrays():
    data = generate_dataset(n_per_batch=4, length=32)
    data["valid_lengths"][0] = 33
    with pytest.raises(ValueError, match="valid_lengths"):
        validate_dataset(data)
    data["valid_lengths"][0] = 32
    data["extra"] = np.asarray([{}], dtype=object)
    with pytest.raises(ValueError, match="Object"):
        validate_dataset(data)


def test_standardization_uses_frozen_training_statistics():
    train = np.array([[0, 3], [2, 3]], dtype=np.float32)
    mean, std = fit_standardizer(train)
    np.testing.assert_allclose(standardize(train, mean, std), [[-1, 0], [1, 0]])
    heldout = np.array([[5, 7]], dtype=np.float32)
    np.testing.assert_allclose(standardize(heldout, mean, std), [[4, 4]])
