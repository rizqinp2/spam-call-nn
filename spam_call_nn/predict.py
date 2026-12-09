"""Inferensi CLI: python -m spam_call_nn.predict --csv panggilan.csv --out hasil.csv"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import keras
import numpy as np
import pandas as pd

from .decision import ThresholdPolicy
from .schema import FEATURE_ORDER
from .scoring import predict_proba


def keras_mismatch_note(card: dict) -> str | None:
    """Peringatan bila model dibuat dengan Keras yang berbeda dari runtime ini.

    Format `.keras` tidak kompatibel antar-versi minor: Keras 3.16 menulis kunci
    `quantization_config` yang ditolak Keras 3.10. Karena itu artefak hanya portabel
    bila versinya sama (lihat pin `keras` di requirements.txt).
    """
    recorded = str(card.get("keras_version") or "").strip()
    if not recorded or recorded == keras.__version__:
        return None
    return f"model dibuat dengan keras {recorded}, runtime ini memakai keras {keras.__version__}"


def load_artifacts(artifacts_dir: Path):
    model_path = artifacts_dir / "spam_call_mlp.keras"
    card_path = artifacts_dir / "model_card.json"
    if not model_path.exists() or not card_path.exists():
        raise SystemExit(f"Artefak belum ada di {artifacts_dir}. Jalankan pelatihan lebih dulu.")

    card = json.loads(card_path.read_text(encoding="utf-8"))
    mismatch = keras_mismatch_note(card)
    if mismatch:
        print(f"Peringatan: {mismatch}.", file=sys.stderr)

    try:
        model = keras.models.load_model(model_path)
    except (TypeError, ValueError) as error:
        detail = f" {mismatch}." if mismatch else ""
        raise SystemExit(
            f"Model di {model_path} gagal dimuat.{detail} "
            f"Pasang keras=={card.get('keras_version', keras.__version__)} yang dipakai saat "
            f"pelatihan, atau latih ulang model dengan runtime ini. "
            f"Pesan Keras: {str(error).splitlines()[0]}"
        ) from error

    preprocessor = joblib.load(artifacts_dir / "preprocessor.joblib")
    return model, preprocessor, card


def frame_from_record(record: dict) -> pd.DataFrame:
    """Ubah satu record JSON menjadi frame satu baris dengan urutan kolom yang benar."""
    missing = [column for column in FEATURE_ORDER if column not in record]
    if missing:
        raise SystemExit(f"Field tidak ditemukan pada record: {missing}")
    return pd.DataFrame([record])[list(FEATURE_ORDER)]


def frame_from_json_file(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"File JSON tidak ditemukan: {path}")
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"File {path} bukan JSON valid: {error}") from error
    if isinstance(record, list):
        return pd.DataFrame(record)[list(FEATURE_ORDER)]
    return frame_from_record(record)


def score_frame(frame: pd.DataFrame, model, preprocessor, policy: ThresholdPolicy) -> pd.DataFrame:
    probabilities = np.asarray(predict_proba(model, preprocessor, frame), dtype=np.float64)
    scored = frame.copy()
    scored["spam_probability"] = np.round(probabilities, 4)
    scored["decision"] = policy.decide_many(probabilities)
    return scored


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description="Skor panggilan sebagai spam atau bukan.")
    parser.add_argument("--csv", type=Path, help="CSV berisi kolom fitur")
    parser.add_argument("--json-file", type=Path, help="file berisi satu atau banyak record JSON")
    parser.add_argument(
        "--json",
        type=str,
        help="record JSON inline; di PowerShell tanda kutip ganda bisa hilang, pakai --json-file",
    )
    parser.add_argument("--out", type=Path, help="simpan hasil scoring ke CSV")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = parser.parse_args(argv)

    selected = [bool(args.csv), bool(args.json_file), bool(args.json)]
    if sum(selected) != 1:
        parser.error("pilih tepat satu: --csv, --json-file, atau --json")

    model, preprocessor, card = load_artifacts(args.artifacts)
    policy = ThresholdPolicy.from_model_card(card)

    if args.json_file:
        frame = frame_from_json_file(args.json_file)
    elif args.json:
        try:
            record = json.loads(args.json)
        except json.JSONDecodeError as error:
            raise SystemExit(
                f"Argumen --json bukan JSON valid ({error}). "
                "Jika memakai PowerShell, gunakan --json-file."
            ) from error
        frame = frame_from_record(record)
    else:
        frame = pd.read_csv(args.csv)
        missing = [column for column in FEATURE_ORDER if column not in frame.columns]
        if missing:
            raise SystemExit(f"Kolom tidak ditemukan: {missing}")
        frame = frame[list(FEATURE_ORDER)]

    scored = score_frame(frame, model, preprocessor, policy)

    if len(scored) == 1:
        record = {
            key: value.item() if hasattr(value, "item") else value
            for key, value in scored.iloc[0].to_dict().items()
        }
        print(json.dumps(record, indent=2, ensure_ascii=False))
    else:
        counts = policy.counts(scored["spam_probability"].to_numpy())
        print(
            f"{len(scored)} panggilan diskor -> "
            f"BLOCK {counts['BLOCK']}, REVIEW {counts['REVIEW']}, ALLOW {counts['ALLOW']} "
            f"(block >= {policy.block:.3f}, review >= {policy.review:.3f})"
        )
        print(scored["spam_probability"].describe().to_string())

    if args.out:
        scored.to_csv(args.out, index=False)
        print(f"Hasil disimpan ke {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
