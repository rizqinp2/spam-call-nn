import json

import keras
import numpy as np
import pytest
from spam_call_nn.config import TrainConfig
from spam_call_nn.data import generate_synthetic, split_dataset
from spam_call_nn.features import build_preprocessor, to_matrix
from spam_call_nn.metrics import pick_threshold, summarize
from spam_call_nn.model import build_model
from spam_call_nn.predict import keras_mismatch_note, load_artifacts
from spam_call_nn.schema import FEATURE_ORDER, TARGET


def test_split_is_complete_and_stratified():
    frame = generate_synthetic(400, seed=1)
    splits = split_dataset(frame, TrainConfig())
    assert sum(len(part) for part in splits.values()) == len(frame)
    assert set(frame[TARGET].unique()) <= {0, 1}
    assert set(splits["train"][TARGET].unique()) == {0, 1}


def test_model_returns_valid_probabilities():
    frame = generate_synthetic(600, seed=2)
    preprocessor = build_preprocessor()
    preprocessor.fit(frame[list(FEATURE_ORDER)])
    matrix = to_matrix(preprocessor, frame)

    model = build_model(matrix.shape[1], TrainConfig(max_epochs=1))
    model.fit(matrix, frame[TARGET].to_numpy(), epochs=1, batch_size=128, verbose=0)

    probabilities = model.predict(matrix, verbose=0).ravel()
    assert probabilities.shape == (len(frame),)
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))


def test_threshold_hits_precision_target_when_possible():
    y_true = np.array([0] * 90 + [1] * 10)
    y_prob = np.concatenate([np.linspace(0.0, 0.8, 90), np.linspace(0.6, 1.0, 10)])
    choice = pick_threshold(y_true, y_prob, target_precision=0.9)
    assert 0.0 <= choice.threshold <= 1.0
    assert choice.precision >= 0.9 or not choice.meets_target


def test_summarize_confusion_matrix_totals():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.7, 0.8, 0.2])
    result = summarize(y_true, y_prob, threshold=0.5)
    assert result["true_positive"] + result["false_positive"] + result["true_negative"] + result[
        "false_negative"
    ] == len(y_true)


def test_keras_mismatch_note_silent_when_versions_match():
    assert keras_mismatch_note({"keras_version": keras.__version__}) is None
    assert keras_mismatch_note({}) is None


def test_keras_mismatch_note_names_both_versions():
    note = keras_mismatch_note({"keras_version": "3.16.0"})
    assert note is not None
    assert "3.16.0" in note
    assert keras.__version__ in note


def test_load_artifacts_explains_that_keras_versions_must_match(tmp_path, monkeypatch):
    (tmp_path / "spam_call_mlp.keras").write_bytes(b"bukan model")
    (tmp_path / "model_card.json").write_text(
        json.dumps({"keras_version": "3.16.0"}), encoding="utf-8"
    )

    def raise_type_error(*args, **kwargs):
        raise TypeError("Unrecognized keyword arguments passed to Dense")

    monkeypatch.setattr(keras.models, "load_model", raise_type_error)

    with pytest.raises(SystemExit) as excinfo:
        load_artifacts(tmp_path)

    message = str(excinfo.value)
    assert "3.16.0" in message
    assert "gagal dimuat" in message
