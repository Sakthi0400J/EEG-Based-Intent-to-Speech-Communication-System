"""tests/test_preprocessing.py — Unit tests for signal preprocessing."""
import numpy as np
import pytest
from neurovoice import N_CHANNELS, SAMPLING_RATE
from neurovoice.preprocessing import (
    design_bandpass_filter,
    apply_bandpass_filter,
    validate_eeg_array,
    SignalPreprocessor,
)
from neurovoice.simulator import EEGSimulator


def make_window(n_samples=500):
    sim = EEGSimulator(random_seed=1)
    return sim.generate_batch("WATER", n_samples, 0.0)


# ── Filter design validation ───────────────────────────────────────────

def test_valid_filter_design():
    b, a = design_bandpass_filter(1.0, 40.0, 250, 4)
    assert len(b) > 0 and len(a) > 0


def test_invalid_lowcut():
    with pytest.raises(ValueError):
        design_bandpass_filter(-1.0, 40.0, 250)


def test_invalid_highcut_above_nyquist():
    with pytest.raises(ValueError):
        design_bandpass_filter(1.0, 130.0, 250)  # Nyquist = 125


def test_lowcut_above_highcut():
    with pytest.raises(ValueError):
        design_bandpass_filter(50.0, 10.0, 250)


def test_zero_order():
    with pytest.raises(ValueError):
        design_bandpass_filter(1.0, 40.0, 250, order=0)


# ── Array validation ───────────────────────────────────────────────────

def test_valid_array_passes():
    arr = np.zeros((N_CHANNELS, 500))
    validate_eeg_array(arr)  # should not raise


def test_wrong_channel_count():
    with pytest.raises(ValueError):
        validate_eeg_array(np.zeros((6, 500)))


def test_1d_array_raises():
    with pytest.raises(ValueError):
        validate_eeg_array(np.zeros(500))


def test_nan_raises():
    arr = np.zeros((N_CHANNELS, 500))
    arr[0, 10] = np.nan
    with pytest.raises(ValueError):
        validate_eeg_array(arr)


# ── Filtering output ───────────────────────────────────────────────────

def test_filter_output_shape():
    window = make_window(500)
    b, a = design_bandpass_filter(1.0, 40.0, 250)
    out = apply_bandpass_filter(window, b, a)
    assert out.shape == window.shape


def test_filter_output_finite():
    window = make_window(500)
    b, a = design_bandpass_filter(1.0, 40.0, 250)
    out = apply_bandpass_filter(window, b, a)
    assert np.all(np.isfinite(out))


def test_filter_too_short_raises():
    sim = EEGSimulator(random_seed=0)
    tiny = sim.generate_batch("WATER", 5, 0.0)
    b, a = design_bandpass_filter(1.0, 40.0, 250)
    with pytest.raises(ValueError):
        apply_bandpass_filter(tiny, b, a)


# ── SignalPreprocessor ─────────────────────────────────────────────────

def test_preprocessor_process_keys():
    proc = SignalPreprocessor()
    window = make_window(500)
    result = proc.process(window)
    for key in ("raw", "filtered", "n_samples", "config", "proc_time", "status"):
        assert key in result, f"Missing key: {key}"


def test_preprocessor_status_completed():
    proc = SignalPreprocessor()
    result = proc.process(make_window(500))
    assert result["status"] == "completed"


def test_preprocessor_filtered_not_equal_raw():
    proc = SignalPreprocessor()
    result = proc.process(make_window(500))
    assert not np.allclose(result["raw"], result["filtered"]), "Filter had no effect"


# ── Spectral Comparison & Frequency Selectivity ───────────────────────

def test_spectral_comparison():
    proc = SignalPreprocessor()
    window = make_window(500)
    res = proc.process(window)
    spectral = proc.compute_spectral_comparison(res["raw"], res["filtered"])
    assert "frequencies" in spectral
    assert "raw_psd_db" in spectral
    assert "filtered_psd_db" in spectral
    assert "band_attenuation_db" in spectral
    assert len(spectral["frequencies"]) == len(spectral["raw_psd_db"])
    assert len(spectral["frequencies"]) == len(spectral["filtered_psd_db"])


def test_filter_passband_selectivity():
    """10 Hz tone inside passband (1-40 Hz) should be transmitted with minimal attenuation."""
    proc = SignalPreprocessor()
    t = np.linspace(0, 2, 500, endpoint=False)
    # Pure 10 Hz sine across 8 channels
    pure_10hz = np.tile(np.sin(2 * np.pi * 10 * t), (N_CHANNELS, 1))
    res = proc.process(pure_10hz)
    # The amplitude of the filtered 10 Hz tone should match the original within 25% (edge transients excluded)
    # Inspect interior samples to exclude filter warmup/boundary effects
    inner_raw = pure_10hz[:, 50:450]
    inner_filt = res["filtered"][:, 50:450]
    ratio = np.std(inner_filt) / np.std(inner_raw)
    assert 0.80 <= ratio <= 1.20, f"Expected passband transmission ~1.0, got {ratio}"


def test_filter_stopband_attenuation():
    """0.2 Hz slow drift and 60 Hz line noise should be strongly attenuated by 1-40 Hz filter."""
    proc = SignalPreprocessor()
    t = np.linspace(0, 2, 500, endpoint=False)
    # 0.2 Hz slow drift + 60 Hz line noise
    noise_drift = np.tile(
        1.5 * np.sin(2 * np.pi * 0.2 * t) + 1.0 * np.sin(2 * np.pi * 60 * t),
        (N_CHANNELS, 1)
    )
    res = proc.process(noise_drift)
    inner_raw = noise_drift[:, 50:450]
    inner_filt = res["filtered"][:, 50:450]
    # Filtered variance should be dramatically less than raw variance (> 80% reduction)
    var_raw = np.var(inner_raw)
    var_filt = np.var(inner_filt)
    attenuation_fraction = 1.0 - (var_filt / var_raw)
    assert attenuation_fraction > 0.80, f"Expected >80% attenuation of out-of-band noise, got {attenuation_fraction:.2%}"
