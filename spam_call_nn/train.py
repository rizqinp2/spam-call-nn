"""Latih model: python -m spam_call_nn.train [--csv data/calls.csv]"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import joblib
import keras

from .config import TrainConfig
from .data import generate_synthetic, load_csv, split_dataset
from .features import build_preprocessor, to_matrix
from .metrics import pick_threshold_policy, summarize
from .model import build_model, compute_class_weights
from .schema import FEATURE_ORDER, TARGET
from .scoring import permutation_importance, predict_proba


def _parse_args(argv: list) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Latih MLP deteksi spam panggilan.")
    parser.add_argument(
        "--csv", type=Path, default=None, help="dataset berlabel; default data sintetis"
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--target-precision", type=float, default=None, help="target presisi band BLOCK"
    )
    parser.add_argument(
        "--review-precision", type=float, default=None, help="target presisi band REVIEW"
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args(argv)


def _build_config(args: argparse.Namespace) -> TrainConfig:
    overrides = {}
    if args.csv is not None:
        overrides["data_path"] = args.csv
    if args.epochs is not None:
        overrides["max_epochs"] = args.epochs
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.target_precision is not None:
        overrides["target_precision"] = args.target_precision
    if args.review_precision is not None:
        overrides["review_precision"] = args.review_precision
    if args.output_dir is not None:
        overrides["artifacts_dir"] = args.output_dir
    if args.seed is not None:
        overrides["seed"] = args.seed
    return replace(TrainConfig(), **overrides)


def main(argv: list | None = None) -> int:
    cfg = _build_config(_parse_args(argv))
    keras.utils.set_random_seed(cfg.seed)

    frame = (
        load_csv(cfg.data_path)
        if cfg.data_path
        else generate_synthetic(
            cfg.n_synthetic_samples, seed=cfg.seed, label_noise=cfg.label_noise_rate
        )
    )
    splits = split_dataset(frame, cfg)
    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]
    print(
        f"data: train={len(train_df)} val={len(val_df)} test={len(test_df)} "
        f"rasio_spam_train={train_df[TARGET].mean():.3f}"
    )

    preprocessor = build_preprocessor()
    preprocessor.fit(train_df[list(FEATURE_ORDER)])

    x_train, y_train = to_matrix(preprocessor, train_df), train_df[TARGET].to_numpy()
    x_val, y_val = to_matrix(preprocessor, val_df), val_df[TARGET].to_numpy()
    y_test = test_df[TARGET].to_numpy()

    model = build_model(x_train.shape[1], cfg)
    model.summary(print_fn=lambda line: print("  " + line))

    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = cfg.artifacts_dir / "spam_call_mlp.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            model_path, monitor="val_auc", mode="max", save_best_only=True
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=cfg.early_stopping_patience,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=cfg.max_epochs,
        batch_size=cfg.batch_size,
        class_weight=compute_class_weights(y_train),
        callbacks=callbacks,
        verbose=2,
    )
    model.save(model_path)

    policy, block_choice, review_choice = pick_threshold_policy(
        y_val,
        predict_proba(model, preprocessor, val_df),
        block_precision=cfg.target_precision,
        review_precision=cfg.review_precision,
    )

    test_prob = predict_proba(model, preprocessor, test_df)
    test_metrics = summarize(y_test, test_prob, policy.block)
    band_counts = policy.counts(test_prob)

    sample = val_df.sample(n=min(2000, len(val_df)), random_state=cfg.seed)
    importance = permutation_importance(
        model, preprocessor, sample, sample[TARGET].to_numpy(), seed=cfg.seed
    )

    joblib.dump(preprocessor, cfg.artifacts_dir / "preprocessor.joblib")
    model_card = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "keras_version": keras.__version__,
        "seed": cfg.seed,
        "epochs_run": len(history.history["loss"]),
        "n_train": int(len(train_df)),
        "features": list(FEATURE_ORDER),
        "thresholds": {
            "block": round(policy.block, 4),
            "review": round(policy.review, 4),
        },
        "threshold_targets": {
            "block_precision": cfg.target_precision,
            "review_precision": cfg.review_precision,
        },
        # Alias lama agar pembaca model card versi sebelumnya tetap bekerja.
        "decision_threshold": round(policy.block, 4),
        "validation": {
            "block": {
                "target_precision": cfg.target_precision,
                **asdict(block_choice),
            },
            "review": {
                "target_precision": cfg.review_precision,
                **asdict(review_choice),
            },
        },
        "test_metrics": test_metrics,
        "test_decisions": band_counts,
        "top_permutation_importance": importance,
    }
    (cfg.artifacts_dir / "model_card.json").write_text(
        json.dumps(model_card, indent=2), encoding="utf-8"
    )

    print("\n=== Kebijakan keputusan (dari set validasi) ===")
    print(
        f"BLOCK   p >= {policy.block:.3f}  "
        f"(presisi {block_choice.precision:.3f}, recall {block_choice.recall:.3f}, "
        f"target {cfg.target_precision:.2f}, tercapai={block_choice.meets_target})"
    )
    print(
        f"REVIEW  p >= {policy.review:.3f}  "
        f"(presisi {review_choice.precision:.3f}, recall {review_choice.recall:.3f}, "
        f"target {cfg.review_precision:.2f}, tercapai={review_choice.meets_target})"
    )
    print(f"ALLOW   p <  {policy.review:.3f}")
    print("\n=== Test set pada threshold BLOCK ===")
    print(json.dumps(test_metrics, indent=2))
    print(f"Distribusi keputusan test: {band_counts}")
    print("\n=== Fitur paling berpengaruh (penurunan AUC) ===")
    for row in importance:
        print(f"  {row['feature']:<26} {row['auc_drop_mean']:+.4f} +/- {row['auc_drop_std']:.4f}")
    print(f"\nArtefak tersimpan di {cfg.artifacts_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
