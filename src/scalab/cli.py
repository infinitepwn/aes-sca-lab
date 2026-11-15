"""Reproducible synthetic smoke demo, CPA/DPA baseline, and profiling CNN.

Run ``python -m scalab.cli --help``. Synthetic smoke results are not estimates
of attacks against a physical device. Real captures must follow the protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
from pathlib import Path

import numpy as np

from .aes import SBOX
from .attacks import cpa_scores, dpa_scores
from .data import fit_standardizer, load_dataset, split_batches, standardize
from .metrics import key_rank, rank_curve, summarize_ranks
from .synthetic import generate_dataset


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def _fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source(data):
    source = np.asarray(data.get("data_source", "unspecified"))
    return str(source.item()) if source.ndim == 0 else "unspecified"


def _config(args):
    return {k: v for k, v in vars(args).items() if k != "func"}


def _provenance(args, data):
    source = _source(data)
    return {
        "schema_version": "0.1",
        "data_source": source,
        "dataset_sha256": _fingerprint(args.data),
        "config": _config(args),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "rank_definition": "zero-based; tied candidates ranked ahead of true key",
        "scope": "one key byte; not full AES-128 key recovery",
        "synthetic_note": (
            "Synthetic HW-only smoke data cannot establish physical-device attack "
            "performance or distinguish all 256 S-box identities from one trace."
        ) if source.startswith("synthetic") else None,
        "resampling_note": (
            "Repeated permutations reuse a finite capture batch; they measure order "
            "sensitivity and are not independent device experiments."
        ),
    }


def _validate_common(args):
    if not 0 <= args.byte < 16:
        raise ValueError("--byte must be between 0 and 15")
    if args.repeats < 1:
        raise ValueError("--repeats must be positive")
    if args.crop_length < 16:
        raise ValueError("--crop-length must be at least 16")


def _crop(data, length):
    if data["traces"].shape[1] < length:
        raise ValueError("Configured crop extends beyond the trace array")
    if np.any(data["valid_lengths"] < length):
        raise ValueError(
            "Configured crop extends into padding. Choose a documented crop before "
            "evaluation or recapture; do not treat zero padding as measured power."
        )
    return np.asarray(data["traces"][:, :length], dtype=np.float32)


def _fixed_key(keys):
    if not len(keys) or not np.all(keys == keys[0]):
        raise ValueError("Every attack batch must use one fixed 16-byte AES key")
    return keys[0]


def _stable_n95(sr, checkpoints):
    for index, value in enumerate(sr):
        if value >= 0.95 and np.all(np.asarray(sr[index:]) >= 0.95):
            return int(checkpoints[index])
    return None


def command_synthetic(args):
    if args.n_per_batch < 2 or args.length < 32:
        raise ValueError("Use --n-per-batch >= 2 and --length >= 32")
    data = generate_dataset(seed=args.seed, n_per_batch=args.n_per_batch,
                            length=args.length)
    data["data_source"] = np.asarray("synthetic_hw")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Use an open handle so the requested output filename is not silently changed.
    with args.output.open("wb") as handle:
        np.savez_compressed(handle, **data)
    print(f"Saved synthetic smoke data to {args.output}; no physical capture occurred.")


def command_baseline(args):
    _validate_common(args)
    if not 0 <= args.bit < 8:
        raise ValueError("--bit must be between 0 and 7")
    if any(n < 2 for n in args.checkpoints):
        raise ValueError("All --checkpoints must be at least 2")
    data = load_dataset(args.data)
    selected = np.asarray(data["batch_ids"]) == args.batch
    if not selected.any():
        raise ValueError(f"Unknown attack batch: {args.batch}")
    keys = data["keys"][selected]
    true_key = int(_fixed_key(keys)[args.byte])
    traces = _crop({"traces": data["traces"][selected],
                    "valid_lengths": data["valid_lengths"][selected]}, args.crop_length)
    plaintexts = data["plaintexts"][selected]
    if len(traces) < 2:
        raise ValueError("CPA/DPA require at least two attack traces")
    checkpoints = sorted(set([n for n in args.checkpoints if n <= len(traces)]
                             + [len(traces)]))
    rng = np.random.default_rng(args.seed)
    ranks = {"CPA": [], "DPA": []}
    for _ in range(args.repeats):
        order = rng.permutation(len(traces))
        repetition = {"CPA": [], "DPA": []}
        for n in checkpoints:
            indices = order[:n]
            scores = {
                "CPA": cpa_scores(traces[indices], plaintexts[indices], byte=args.byte),
                "DPA": dpa_scores(traces[indices], plaintexts[indices],
                                  byte=args.byte, bit=args.bit),
            }
            for name, values in scores.items():
                repetition[name].append(key_rank(values, true_key))
        for name in ranks:
            ranks[name].append(repetition[name])
    results = {}
    final_scores = {
        "CPA": cpa_scores(traces, plaintexts, byte=args.byte),
        "DPA": dpa_scores(traces, plaintexts, byte=args.byte, bit=args.bit),
    }
    for name, values in ranks.items():
        values = np.asarray(values)
        ge = values.mean(axis=0)
        sr = (values == 0).mean(axis=0)
        results[name] = {
            "checkpoints": checkpoints,
            "rank_curves": values,
            "ge": ge,
            "sr": sr,
            "n95": _stable_n95(sr, checkpoints),
            "n95_note": "First stable SR >= 0.95 on this finite checkpoint grid; null is censored.",
            "final_scores": final_scores[name],
            "best_guess": int(np.argmax(final_scores[name])),
        }
    payload = _provenance(args, data)
    payload.update({"attack_batch": args.batch, "target_byte": args.byte,
                    "results": results})
    _write_json(args.output, payload)
    print(f"Saved CPA/DPA byte-{args.byte} evaluation to {args.output}")


def command_train(args):
    _validate_common(args)
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        raise ValueError("Epochs, batch size, and learning rate must be positive")
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
        from .models import SmallCNN
    except ImportError as exc:
        raise ImportError("CNN training needs PyTorch: pip install -e '.[ml]'") from exc

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable")
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)

    data = load_dataset(args.data)
    train, validation, test = split_batches(
        data, args.train_batches, args.val_batches, args.test_batches)
    train_labels = SBOX[np.bitwise_xor(train["plaintexts"][:, args.byte],
                                      train["keys"][:, args.byte])]
    class_counts = np.bincount(train_labels.astype(np.int64), minlength=256)
    missing_classes = np.flatnonzero(class_counts == 0)
    print(f"Training label coverage: {256 - len(missing_classes)}/256 ID classes")
    if len(missing_classes):
        if _source(data).startswith("synthetic"):
            print("WARNING: missing training classes; synthetic smoke run only. "
                  "This model is not a valid ID-256 performance benchmark.")
        else:
            raise ValueError(
                f"Training data misses {len(missing_classes)} ID classes. Collect more "
                "profiling traces before fitting the ID-256 benchmark."
            )
    train_x = _crop(train, args.crop_length)
    validation_x = _crop(validation, args.crop_length)
    test_x = _crop(test, args.crop_length)
    mean, std = fit_standardizer(train_x)
    train_x = standardize(train_x, mean, std)
    validation_x = standardize(validation_x, mean, std)
    test_x = standardize(test_x, mean, std)

    # Only profiling/validation keys create supervised labels. The network sees x only.
    def make_loader(part, x, shuffle=False):
        labels = SBOX[np.bitwise_xor(part["plaintexts"][:, args.byte],
                                    part["keys"][:, args.byte])].astype(np.int64)
        tensors = TensorDataset(torch.from_numpy(x.astype(np.float32))[:, None, :],
                                torch.from_numpy(labels))
        generator = torch.Generator().manual_seed(args.seed)
        return DataLoader(tensors, batch_size=args.batch_size, shuffle=shuffle,
                          generator=generator, num_workers=0)

    train_loader = make_loader(train, train_x, shuffle=True)
    validation_loader = make_loader(validation, validation_x)
    model = SmallCNN().to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    best_loss = float("inf")
    best_state = None
    best_epoch = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        count = 0
        for x, labels in train_loader:
            x, labels = x.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(x), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x)
            count += len(x)
        model.eval()
        validation_loss = 0.0
        correct = 0
        with torch.no_grad():
            for x, labels in validation_loader:
                x, labels = x.to(device), labels.to(device)
                logits = model(x)
                validation_loss += loss_function(logits, labels).item() * len(x)
                correct += (logits.argmax(dim=1) == labels).sum().item()
        validation_loss /= len(validation_x)
        row = {"epoch": epoch, "train_loss": total_loss / count,
               "val_loss": validation_loss,
               "val_accuracy": correct / len(validation_x)}
        if not np.isfinite([row["train_loss"], row["val_loss"]]).all():
            raise ValueError("Training produced nonfinite losses; check traces and settings")
        history.append(row)
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        print(f"epoch {epoch}/{args.epochs}: train_loss={row['train_loss']:.4f} "
              f"val_loss={validation_loss:.4f}")

    model.load_state_dict(best_state)
    model.eval()
    predictions = []
    # Inference consumes power only; plaintext/key metadata is used afterwards by scorer.
    with torch.no_grad():
        for start in range(0, len(test_x), args.batch_size):
            x = torch.from_numpy(test_x[start:start + args.batch_size].astype(np.float32))
            predictions.append(torch.log_softmax(model(x[:, None, :].to(device)), dim=1)
                               .cpu().numpy())
    log_probs = np.concatenate(predictions)
    rng = np.random.default_rng(args.seed)
    evaluations = {}
    for batch in args.test_batches:
        mask = np.asarray(test["batch_ids"]) == batch
        true_key = int(_fixed_key(test["keys"][mask])[args.byte])
        batch_log_probs = log_probs[mask]
        batch_plaintexts = test["plaintexts"][mask]
        curves = []
        for _ in range(args.repeats):
            order = rng.permutation(len(batch_log_probs))
            curves.append(rank_curve(batch_log_probs[order], batch_plaintexts[order],
                                     true_key, byte=args.byte))
        summary = summarize_ranks(np.asarray(curves))
        summary["checkpoints"] = np.arange(1, len(batch_log_probs) + 1)
        summary["rank_curves"] = curves
        evaluations[batch] = summary

    args.output.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": best_state, "architecture": "SmallCNN-ID256",
                "crop_length": args.crop_length, "target_byte": args.byte},
               args.output / "model.pt")
    np.savez(args.output / "standardizer.npz", mean=mean, std=std)
    metadata = _provenance(args, data)
    metadata.update({"torch_version": str(torch.__version__),
                     "seed_note": "Seeds recorded; identical GPU results across platforms are not guaranteed.",
                     "model": "SmallCNN-ID256", "best_epoch": best_epoch,
                     "target_byte": args.byte, "history": history,
                     "training_label_counts": class_counts,
                     "missing_training_classes": missing_classes,
                     "test_batches": evaluations})
    _write_json(args.output / "metrics.json", metadata)
    _write_json(args.output / "config.json", _config(args))
    print(f"Saved CNN model, train-only standardizer, configuration and metrics to {args.output}")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    synthetic = commands.add_parser("synthetic", help="Generate clearly marked synthetic HW smoke data")
    synthetic.add_argument("--output", type=Path, default=Path("data/synthetic.npz"))
    synthetic.add_argument("--seed", type=int, default=42)
    synthetic.add_argument("--n-per-batch", type=int, default=256)
    synthetic.add_argument("--length", type=int, default=256)
    synthetic.set_defaults(func=command_synthetic)

    def common(p):
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--byte", type=int, default=0)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--repeats", type=int, default=10)
        p.add_argument("--crop-length", type=int, default=128,
                       help="Prespecified [0, L) window; must fit every relevant valid trace")

    baseline = commands.add_parser("baseline", help="Evaluate CPA and bit-DPA on one fixed-key batch")
    common(baseline)
    baseline.add_argument("--output", type=Path, default=Path("runs/baseline.json"))
    baseline.add_argument("--batch", default="test-0")
    baseline.add_argument("--bit", type=int, default=0)
    baseline.add_argument("--checkpoints", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    baseline.set_defaults(func=command_baseline)

    train = commands.add_parser("train", help="Train a trace-only ID-256 CNN and evaluate held-out batches")
    common(train)
    train.add_argument("--output", type=Path, default=Path("runs/cnn"))
    train.add_argument("--epochs", type=int, default=3)
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--train-batches", nargs="+", default=["train-0", "train-1"])
    train.add_argument("--val-batches", nargs="+", default=["val-0"])
    train.add_argument("--test-batches", nargs="+", default=["test-0", "test-1", "test-2"])
    train.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    train.set_defaults(func=command_train)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except (ValueError, FileNotFoundError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
