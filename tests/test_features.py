"""tests/test_features.py — Unit tests for feature extraction."""
import numpy as np
import pytest
from neurovoice import (
    N_CHANNELS, SAMPLING_RATE, TOTAL_FEATURES,
    FEATURES_PER_CHANNEL, FREQ_BANDS,
)
from neurovoice.features import (
    extract_features, extract_features_with_metadata, compute_band_power, get_feature_config,
    BAND_ORDER, STAT_ORDER,
)
from neurovoice.simulator import EEGSimulator
from neurovoice.preprocessing import SignalPreprocessor


def make_filtered(n_samples=500):
    sim = EEGSimulator(random_seed=2)
    raw = sim.generate_batch("WATER", n_samples, 0.0)
    proc = SignalPreprocessor()
    return proc.process(raw)["filtered"]


# ── Feature vector dimensions ──────────────────────────────────────────

def test_feature_vector_length():
    filt = make_filtered(500)
    fv = extract_features(filt, SAMPLING_RATE)
    assert fv.shape == (TOTAL_FEATURES,), f"Expected ({TOTAL_FEATURES},), got {fv.shape}"


def test_feature_vector_total_64():
    assert TOTAL_FEATURES == 64, f"Expected 64 features, got {TOTAL_FEATURES}"


def test_features_finite():
    filt = make_filtered(500)
    fv = extract_features(filt, SAMPLING_RATE)
    assert np.all(np.isfinite(fv)), "Feature vector contains non-finite values"


def test_features_not_all_zero():
    filt = make_filtered(500)
    fv = extract_features(filt, SAMPLING_RATE)
    assert np.any(fv != 0), "Feature vector is all zeros — check signal generation"


# ── Feature-order consistency ──────────────────────────────────────────

def test_band_order_length():
    assert len(BAND_ORDER) == 5, "Expected 5 frequency bands"


def test_stat_order_length():
    assert len(STAT_ORDER) == 3, "Expected 3 statistical features"


def test_features_per_channel():
    assert FEATURES_PER_CHANNEL == 8, f"Expected 8 features/channel, got {FEATURES_PER_CHANNEL}"


def test_feature_order_consistent_across_calls():
    """Two calls on the same data must produce identical feature vectors."""
    filt = make_filtered(500)
    fv1 = extract_features(filt, SAMPLING_RATE)
    fv2 = extract_features(filt, SAMPLING_RATE)
    assert np.allclose(fv1, fv2), "Feature extraction is not deterministic"


def test_different_classes_produce_different_features():
    """Different simulated intents should produce different feature vectors."""
    sim = EEGSimulator(random_seed=0)
    proc = SignalPreprocessor()
    vectors = []
    for intent in ["WATER", "HELP", "YES", "NO", "PAIN"]:
        raw  = sim.generate_batch(intent, 500, 0.0)
        filt = proc.process(raw)["filtered"]
        fv   = extract_features(filt, SAMPLING_RATE)
        vectors.append(fv)
    # At least some pairs must differ
    identical_pairs = sum(
        1 for i in range(len(vectors)) for j in range(i+1, len(vectors))
        if np.allclose(vectors[i], vectors[j])
    )
    assert identical_pairs == 0, "All class feature vectors are identical — check simulator profiles"


# ── Metadata ────────────────────────────────────────────────────────────

def test_extract_with_metadata_keys():
    filt = make_filtered(500)
    result = extract_features_with_metadata(filt, SAMPLING_RATE)
    for key in ("features", "n_features", "band_powers", "heatmap", "statistics", "proc_time_ms"):
        assert key in result, f"Missing key: {key}"


def test_heatmap_shape():
    filt = make_filtered(500)
    result = extract_features_with_metadata(filt, SAMPLING_RATE)
    hm = result["heatmap"]
    assert len(hm) == N_CHANNELS, f"Heatmap rows should equal N_CHANNELS ({N_CHANNELS})"
    assert len(hm[0]) == len(FREQ_BANDS), f"Heatmap cols should equal n_bands ({len(FREQ_BANDS)})"


# ── Invalid input ────────────────────────────────────────────────────────

def test_1d_input_raises():
    with pytest.raises(ValueError):
        extract_features(np.zeros(500), SAMPLING_RATE)


def test_wrong_channel_count_raises():
    with pytest.raises(ValueError):
        extract_features(np.zeros((5, 500)), SAMPLING_RATE)


# ── Feature config ────────────────────────────────────────────────────────

def test_get_feature_config():
    cfg = get_feature_config()
    assert cfg["n_features"] == TOTAL_FEATURES
    assert cfg["n_channels"] == N_CHANNELS
    assert len(cfg["band_order"]) == 5


# ── Band power ─────────────────────────────────────────────────────────

def test_band_power_returns_float():
    sig = np.sin(2 * np.pi * 10 * np.linspace(0, 2, 500))  # 10 Hz tone
    power = compute_band_power(sig, SAMPLING_RATE, 8.0, 13.0)
    assert isinstance(power, float)
    assert power >= 0.0


def test_relative_band_powers():
    filt = make_filtered(500)
    meta = extract_features_with_metadata(filt, SAMPLING_RATE)
    assert "relative_band_powers" in meta
    rbp = meta["relative_band_powers"]
    for ch_name, bands in rbp.items():
        total_p = sum(bands.values())
        assert abs(total_p - 1.0) < 1e-4, f"Relative band power for {ch_name} should sum to ~1.0, got {total_p}"


def test_feature_names_mapping():
    cfg = get_feature_config()
    assert "feature_names" in cfg
    assert len(cfg["feature_names"]) == TOTAL_FEATURES
    assert cfg["feature_names"][0].startswith("Fp1_")
    assert cfg["feature_names"][-1].startswith("O2_")
