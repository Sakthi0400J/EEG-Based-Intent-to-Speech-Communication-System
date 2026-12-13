"""tests/test_decoder.py — Unit tests for the EEG decoder."""
import numpy as np
import pytest
import tempfile
from pathlib import Path
from neurovoice import CLASSES, TOTAL_FEATURES
from neurovoice.decoder import EEGDecoder


@pytest.fixture(scope="module")
def trained_decoder(tmp_path_factory):
    """Train a decoder once and reuse across tests in this module."""
    d = tmp_path_factory.mktemp("models")
    dec = EEGDecoder(
        model_path  = d / "model.joblib",
        config_path = d / "config.json",
        random_state = 0,
    )
    dec.train(n_trials_per_class=15, trial_duration=1.0)
    return dec


# ── Training ────────────────────────────────────────────────────────────

def test_train_returns_summary(trained_decoder):
    assert trained_decoder.model_loaded


def test_model_n_estimators(trained_decoder):
    assert trained_decoder.model.n_estimators == 150


def test_train_produces_valid_eval(trained_decoder):
    ev = trained_decoder.evaluation_results
    assert ev is not None
    assert 0.0 <= ev["accuracy"] <= 1.0
    assert 0.0 <= ev["f1_macro"] <= 1.0
    assert ev["n_train"] > 0
    assert ev["n_test"]  > 0


def test_confusion_matrix_shape(trained_decoder):
    cm = trained_decoder.evaluation_results["confusion_matrix"]
    assert len(cm) == len(CLASSES)
    assert len(cm[0]) == len(CLASSES)


# ── Inference ────────────────────────────────────────────────────────────

def test_predict_valid_class(trained_decoder):
    fv = np.random.default_rng(42).random(TOTAL_FEATURES)
    result = trained_decoder.predict(fv)
    assert result["predicted_class"] in CLASSES


def test_predict_returns_scores_for_all_classes(trained_decoder):
    fv = np.random.default_rng(0).random(TOTAL_FEATURES)
    result = trained_decoder.predict(fv)
    for cls in CLASSES:
        assert cls in result["scores"]


def test_predict_scores_sum_to_one(trained_decoder):
    fv = np.random.default_rng(7).random(TOTAL_FEATURES)
    result = trained_decoder.predict(fv)
    total = sum(result["scores"].values())
    assert abs(total - 1.0) < 1e-3, f"Scores sum to {total}, expected ~1.0"


def test_predict_has_prediction_id(trained_decoder):
    fv = np.random.default_rng(12).random(TOTAL_FEATURES)
    result = trained_decoder.predict(fv)
    assert "prediction_id" in result
    assert result["prediction_id"].startswith("pred_")


def test_predict_confidence_and_threshold(trained_decoder):
    fv = np.random.default_rng(15).random(TOTAL_FEATURES)
    result = trained_decoder.predict(fv)
    assert "confidence" in result
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["confidence_threshold"] == 0.40
    assert isinstance(result["is_uncertain"], bool)


def test_uncertainty_threshold_logic(trained_decoder):
    # With a high threshold, prediction should be flagged uncertain
    trained_decoder.confidence_threshold = 0.999
    fv = np.random.default_rng(20).random(TOTAL_FEATURES)
    result = trained_decoder.predict(fv)
    assert result["is_uncertain"] is True
    assert result["uncertainty_reason"] is not None
    # Reset threshold back to default
    trained_decoder.confidence_threshold = 0.40


def test_top_features_structure(trained_decoder):
    assert hasattr(trained_decoder, "top_features")
    top_f = trained_decoder.top_features
    assert len(top_f) == 10
    for item in top_f:
        assert "rank" in item
        assert "name" in item
        assert "importance" in item
        assert "index" in item
        assert item["importance"] >= 0.0


def test_model_comparison_structure(trained_decoder):
    assert hasattr(trained_decoder, "model_comparison")
    comp = trained_decoder.model_comparison
    assert "primary" in comp
    assert "benchmark" in comp
    for key in ("primary", "benchmark"):
        m = comp[key]
        assert "accuracy" in m
        assert "balanced_accuracy" in m
        assert "f1_macro" in m


def test_predict_wrong_feature_dim(trained_decoder):
    with pytest.raises(ValueError):
        trained_decoder.predict(np.zeros(30))


def test_predict_mode_is_synthetic(trained_decoder):
    fv = np.random.default_rng(1).random(TOTAL_FEATURES)
    result = trained_decoder.predict(fv)
    assert result["mode"] == "synthetic"


# ── Save / load ────────────────────────────────────────────────────────────

def test_save_and_reload(tmp_path):
    dec = EEGDecoder(
        model_path  = tmp_path / "m.joblib",
        config_path = tmp_path / "c.json",
        random_state = 0,
    )
    dec.train(n_trials_per_class=10, trial_duration=1.0)

    dec2 = EEGDecoder(
        model_path  = tmp_path / "m.joblib",
        config_path = tmp_path / "c.json",
    )
    assert dec2.load()
    assert dec2.model_loaded

    fv = np.random.default_rng(5).random(TOTAL_FEATURES)
    r1 = dec.predict(fv)
    r2 = dec2.predict(fv)
    assert r1["predicted_class"] == r2["predicted_class"]


# ── Unloaded decoder ─────────────────────────────────────────────────────

def test_predict_without_loading_raises(tmp_path):
    dec = EEGDecoder(
        model_path  = tmp_path / "missing.joblib",
        config_path = tmp_path / "missing.json",
    )
    with pytest.raises(RuntimeError):
        dec.predict(np.zeros(TOTAL_FEATURES))
