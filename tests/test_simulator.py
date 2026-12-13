"""tests/test_simulator.py — Unit tests for the EEG simulator."""
import numpy as np
import pytest
from neurovoice import CLASSES, N_CHANNELS, SAMPLING_RATE
from neurovoice.simulator import EEGSimulator


def make_sim():
    return EEGSimulator(sampling_rate=SAMPLING_RATE, batch_size=25, random_seed=0)


# ── Array dimension tests ─────────────────────────────────────────────

def test_batch_shape():
    sim = make_sim()
    batch = sim.generate_batch("WATER", 25, 0.0)
    assert batch.shape == (N_CHANNELS, 25), f"Expected ({N_CHANNELS}, 25), got {batch.shape}"


def test_batch_all_intents():
    sim = make_sim()
    for intent in CLASSES:
        batch = sim.generate_batch(intent, 50, 0.0)
        assert batch.shape == (N_CHANNELS, 50)


def test_batch_finite_values():
    sim = make_sim()
    for intent in CLASSES:
        batch = sim.generate_batch(intent, 100, 0.0)
        assert np.all(np.isfinite(batch)), f"Non-finite values in batch for {intent}"


def test_buffer_shape():
    sim = make_sim()
    buf = sim.get_buffer()
    assert buf.shape[0] == N_CHANNELS
    assert buf.shape[1] > 0


# ── Invalid intent ─────────────────────────────────────────────────────

def test_invalid_intent_raises():
    sim = make_sim()
    with pytest.raises(ValueError):
        sim.set_intent("FLYING")


# ── Start / pause / resume / reset ────────────────────────────────────

def test_start_stop():
    sim = make_sim()
    assert not sim.is_running
    sim.start()
    import time; time.sleep(0.15)
    assert sim.is_running
    sim.stop()

def test_pause_resume():
    sim = make_sim()
    sim.start()
    import time; time.sleep(0.15)
    sim.pause()
    assert sim.is_paused
    count_before = sim.sample_count
    time.sleep(0.15)
    count_after = sim.sample_count
    assert count_after == count_before, "Samples should not accumulate while paused"
    sim.resume()
    assert not sim.is_paused
    sim.stop()

def test_reset():
    sim = make_sim()
    sim.start()
    import time; time.sleep(0.2)
    sim.stop()
    time.sleep(0.1)
    sim.reset()
    assert sim.sample_count == 0
    assert not sim.is_running

# ── Dataset generation ─────────────────────────────────────────────────

def test_dataset_shapes():
    sim = make_sim()
    Xtr, ytr, Xte, yte = sim.generate_dataset(n_trials_per_class=10, trial_duration=1.0)
    n_ch = N_CHANNELS
    n_s  = SAMPLING_RATE  # 1 second
    assert Xtr.ndim == 3 and Xtr.shape[1] == n_ch and Xtr.shape[2] == n_s
    assert Xte.ndim == 3 and Xte.shape[1] == n_ch and Xte.shape[2] == n_s
    assert len(ytr) == Xtr.shape[0]
    assert len(yte) == Xte.shape[0]


def test_dataset_no_overlap():
    """Training and test sets must not be identical rows."""
    sim = make_sim()
    Xtr, ytr, Xte, yte = sim.generate_dataset(n_trials_per_class=10, trial_duration=1.0)
    for te_row in Xte:
        for tr_row in Xtr:
            assert not np.allclose(te_row, tr_row), "Identical trial found in both splits"


def test_dataset_all_classes_present():
    sim = make_sim()
    _, ytr, _, yte = sim.generate_dataset(n_trials_per_class=10, trial_duration=1.0)
    for cls_idx in range(len(CLASSES)):
        assert cls_idx in ytr, f"Class {cls_idx} missing from training set"
        assert cls_idx in yte, f"Class {cls_idx} missing from test set"


def test_reproducibility():
    s1 = EEGSimulator(random_seed=99)
    s2 = EEGSimulator(random_seed=99)
    b1 = s1.generate_batch("WATER", 50, 0.0)
    b2 = s2.generate_batch("WATER", 50, 0.0)
    assert np.allclose(b1, b2), "Identical seeds should produce identical batches"


# ── Noise scale & Speed controls ──────────────────────────────────────

def test_noise_scaling():
    sim_low = EEGSimulator(random_seed=42, noise_scale=0.1)
    sim_high = EEGSimulator(random_seed=42, noise_scale=3.0)
    b_low = sim_low.generate_batch("WATER", 250, 0.0)
    b_high = sim_high.generate_batch("WATER", 250, 0.0)
    # Higher noise scale should produce higher overall variance
    assert np.var(b_high) > np.var(b_low)


def test_set_noise_scale_clamped():
    sim = make_sim()
    sim.set_noise_scale(0.0)
    assert sim.noise_scale == 0.0
    sim.set_noise_scale(5.0)
    assert sim.noise_scale == 5.0
    sim.set_noise_scale(-1.0)  # clamped to 0.0
    assert sim.noise_scale == 0.0
    sim.set_noise_scale(10.0)  # clamped to 5.0
    assert sim.noise_scale == 5.0


def test_speed_factor_clamped():
    sim = make_sim()
    sim.set_speed_factor(2.0)
    assert sim.speed_factor == 2.0
    sim.set_speed_factor(0.1)  # clamped to 0.25
    assert sim.speed_factor == 0.25
    sim.set_speed_factor(10.0)  # clamped to 4.0
    assert sim.speed_factor == 4.0


# ── Signal Quality Index (SQI) ─────────────────────────────────────────

def test_signal_quality_index_range():
    sim = make_sim()
    batch = sim.generate_batch("WATER", 250, 0.0)
    sqi = sim.compute_sqi(batch)
    assert 0.0 <= sqi <= 100.0


# ── Batch metadata & telemetry ─────────────────────────────────────────

def test_batch_metadata():
    sim = make_sim()
    sim.start()
    import time; time.sleep(0.15)
    meta = sim.get_status()
    assert "experiment_id" in meta
    assert "batch_seq" in meta
    assert "sample_count" in meta
    assert "sqi" in meta
    assert "noise_scale" in meta
    assert "speed_factor" in meta
    sim.stop()
