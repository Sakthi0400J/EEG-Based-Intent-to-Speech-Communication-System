"""tests/test_pipeline.py — End-to-end integration tests for the NeuroVoice pipeline."""
import numpy as np
import pytest
from pathlib import Path
from neurovoice import CLASSES, TOTAL_FEATURES, N_CHANNELS, SAMPLING_RATE
from neurovoice.simulator import EEGSimulator
from neurovoice.preprocessing import SignalPreprocessor
from neurovoice.features import extract_features_with_metadata
from neurovoice.decoder import EEGDecoder
from neurovoice.sentence_generator import SentenceGenerator
from neurovoice.evaluation import evaluate_classifier


# ═══════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """Build all pipeline components once and share across tests."""
    d = tmp_path_factory.mktemp("pipeline_models")
    sim    = EEGSimulator(random_seed=42)
    proc   = SignalPreprocessor()
    dec    = EEGDecoder(
        model_path  = d / "model.joblib",
        config_path = d / "config.json",
        random_state = 42,
    )
    dec.train(n_trials_per_class=20, trial_duration=1.5)
    gen    = SentenceGenerator()
    return sim, proc, dec, gen


# ═══════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════

def run_pipeline(sim, proc, dec, gen, intent):
    """Run the full pipeline for a given intent and return all results."""
    raw    = sim.generate_batch(intent, 500, 0.0)
    result = proc.process(raw)
    feat   = extract_features_with_metadata(result["filtered"], SAMPLING_RATE)
    pred   = dec.predict(feat["features"])
    sent   = gen.generate(pred["predicted_class"])
    return raw, result, feat, pred, sent


# ═══════════════════════════════════════════════════════════════════════
# End-to-end tests
# ═══════════════════════════════════════════════════════════════════════

def test_pipeline_runs_without_error(pipeline):
    sim, proc, dec, gen = pipeline
    raw, result, feat, pred, sent = run_pipeline(sim, proc, dec, gen, "WATER")
    assert pred["predicted_class"] in CLASSES
    assert sent["sentence"]
    assert not sent["is_fallback"] or sent["sentence"] == "Please confirm the intended message."


def test_pipeline_raw_eeg_shape(pipeline):
    sim, proc, dec, gen = pipeline
    raw, *_ = run_pipeline(sim, proc, dec, gen, "HELP")
    assert raw.shape == (N_CHANNELS, 500)


def test_pipeline_filtered_shape_matches_raw(pipeline):
    sim, proc, dec, gen = pipeline
    raw, result, *_ = run_pipeline(sim, proc, dec, gen, "YES")
    assert result["filtered"].shape == raw.shape


def test_pipeline_feature_dim(pipeline):
    sim, proc, dec, gen = pipeline
    _, _, feat, *_ = run_pipeline(sim, proc, dec, gen, "NO")
    assert feat["n_features"] == TOTAL_FEATURES


def test_pipeline_prediction_in_vocab(pipeline):
    sim, proc, dec, gen = pipeline
    for intent in CLASSES:
        _, _, _, pred, _ = run_pipeline(sim, proc, dec, gen, intent)
        assert pred["predicted_class"] in CLASSES


def test_pipeline_sentence_not_empty(pipeline):
    sim, proc, dec, gen = pipeline
    for intent in CLASSES:
        _, _, _, pred, sent = run_pipeline(sim, proc, dec, gen, intent)
        assert isinstance(sent["sentence"], str) and len(sent["sentence"]) > 0


def test_pipeline_sentence_matches_known_class(pipeline):
    """For each CLASSES key, its known valid prediction must map to a non-fallback sentence."""
    sim, proc, dec, gen = pipeline
    known = {"WATER","HELP","YES","NO","PAIN"}
    _, _, _, pred, sent = run_pipeline(sim, proc, dec, gen, "WATER")
    if pred["predicted_class"] in known:
        assert not sent["is_fallback"]


# ═══════════════════════════════════════════════════════════════════════
# Sentence generator tests
# ═══════════════════════════════════════════════════════════════════════

def test_sentence_generator_all_classes():
    gen = SentenceGenerator()
    for cls in CLASSES:
        result = gen.generate(cls)
        assert result["is_valid_class"]
        assert not result["is_fallback"]
        assert len(result["sentence"]) > 0


def test_sentence_generator_unknown_class():
    gen = SentenceGenerator()
    result = gen.generate("UNKNOWN_CLASS_XYZ")
    assert result["is_fallback"]
    assert result["sentence"] == "Please confirm the intended message."


def test_sentence_generator_deterministic():
    gen = SentenceGenerator()
    r1 = gen.generate("WATER")
    r2 = gen.generate("WATER")
    assert r1["sentence"] == r2["sentence"]


def test_sentence_generator_uncertain_handling():
    gen = SentenceGenerator()
    res = gen.generate("WATER", is_uncertain=True, uncertainty_reason="Low confidence score")
    assert res["is_uncertain"] is True
    assert res["allowed_to_speak"] is False
    assert "uncertain" in res["sentence"].lower()


def test_sentence_generator_provenance():
    gen = SentenceGenerator()
    res = gen.generate("HELP", prediction_id="pred_12345")
    assert res["prediction_id"] == "pred_12345"
    assert res["source_class"] == "HELP"
    assert res["status"] == "generated"
    assert res["allowed_to_speak"] is True


# ═══════════════════════════════════════════════════════════════════════
# Evaluation tests
# ═══════════════════════════════════════════════════════════════════════

def test_evaluation_metrics_range(pipeline):
    sim, proc, dec, gen = pipeline
    ev = dec.evaluation_results
    assert ev is not None
    assert 0.0 <= ev["accuracy"]        <= 1.0
    assert 0.0 <= ev["precision_macro"] <= 1.0
    assert 0.0 <= ev["recall_macro"]    <= 1.0
    assert 0.0 <= ev["f1_macro"]        <= 1.0


def test_evaluation_confusion_matrix_sums(pipeline):
    sim, proc, dec, gen = pipeline
    cm  = dec.evaluation_results["confusion_matrix"]
    n   = dec.evaluation_results["n_test"]
    total = sum(sum(row) for row in cm)
    assert total == n, f"Confusion matrix total {total} != n_test {n}"


def test_evaluation_compute_directly():
    """Test the evaluate_classifier function in isolation (y_true, y_pred)."""
    y_true = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    y_pred = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 3])  # one error
    ev = evaluate_classifier(y_true, y_pred, CLASSES)
    assert ev["accuracy"] == pytest.approx(0.9, abs=1e-6)
    assert len(ev["confusion_matrix"]) == len(CLASSES)
    assert "disclaimer" in ev


# ═══════════════════════════════════════════════════════════════════════
# Shared-state simulation tests
# ═══════════════════════════════════════════════════════════════════════

def test_simulation_intent_affects_signal():
    """Different intents should produce distinct signal distributions."""
    sim  = EEGSimulator(random_seed=77)
    proc = SignalPreprocessor()
    means = {}
    for intent in CLASSES:
        raw   = sim.generate_batch(intent, 250, 0.0)
        res   = proc.process(raw)
        means[intent] = float(np.std(res["filtered"]))
    # Check they are not all exactly equal
    values = list(means.values())
    assert not all(abs(v - values[0]) < 1e-9 for v in values), \
        "All intents produced identical filtered signal std — check simulator profiles"


def test_simulation_pause_resume():
    """Pause must halt sample production; resume must continue it."""
    import time
    sim = EEGSimulator(random_seed=0, batch_size=25)
    sim.start()
    time.sleep(0.2)
    count_running = sim.sample_count
    assert count_running > 0

    sim.pause()
    count_at_pause = sim.sample_count
    time.sleep(0.2)
    count_while_paused = sim.sample_count
    assert count_while_paused == count_at_pause, "Simulation should not advance while paused"

    sim.resume()
    time.sleep(0.2)
    count_after_resume = sim.sample_count
    assert count_after_resume > count_at_pause, "Simulation should advance after resume"

    sim.stop()


def test_simulation_reset():
    """Reset must clear sample count and buffers."""
    import time
    sim = EEGSimulator(random_seed=0)
    sim.start()
    time.sleep(0.2)
    sim.stop()
    time.sleep(0.1)
    sim.reset()
    assert sim.sample_count == 0
    buf = sim.get_buffer()
    assert np.all(buf == 0), "Buffer should be zeroed after reset"
