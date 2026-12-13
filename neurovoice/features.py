"""
features.py — EEG feature extraction for NeuroVoice.

Computes a canonical 64-element feature vector from a preprocessed multichannel EEG window.
The same function is used during both model training and live inference to ensure
strict feature order invariance and schema compatibility.

Canonical Feature Layout (8 channels × 8 features = 64 features):
  For each channel c in [Fp1, Fp2, F3, F4, C3, C4, O1, O2]:
    1. delta_power     (1.0 – 4.0 Hz, Welch PSD mean)
    2. theta_power     (4.0 – 8.0 Hz, Welch PSD mean)
    3. alpha_power     (8.0 – 13.0 Hz, Welch PSD mean)
    4. beta_power      (13.0 – 30.0 Hz, Welch PSD mean)
    5. low_gamma_power (30.0 – 40.0 Hz, Welch PSD mean)
    6. mean_amplitude  (signal mean)
    7. variance        (signal variance)
    8. std_deviation   (signal standard deviation)
"""

import time
import numpy as np
from typing import Dict, Any, List

from neurovoice import (
    CHANNELS, FREQ_BANDS, SAMPLING_RATE,
    N_CHANNELS, N_BAND_FEATURES, N_STAT_FEATURES,
    FEATURES_PER_CHANNEL, TOTAL_FEATURES,
)

# Canonical ordering (must remain strictly invariant)
BAND_ORDER: List[str] = ["delta", "theta", "alpha", "beta", "low_gamma"]
STAT_ORDER: List[str] = ["mean", "variance", "std"]


def compute_band_power(
    signal_1d: np.ndarray,
    fs: int,
    lowcut: float,
    highcut: float,
) -> float:
    """
    Compute average power in a frequency band using Welch's method.

    Parameters
    ----------
    signal_1d : np.ndarray
        1D time-series signal.
    fs : int
        Sampling frequency in Hz.
    lowcut, highcut : float
        Frequency boundaries in Hz.

    Returns
    -------
    float : Average power spectral density in the band.
    """
    from scipy.signal import welch

    nperseg = min(256, len(signal_1d))
    freqs, psd = welch(signal_1d, fs=fs, nperseg=nperseg)

    mask = (freqs >= lowcut) & (freqs < highcut)
    if not np.any(mask):
        return 0.0

    return float(np.mean(psd[mask]))


def extract_features(
    filtered_eeg: np.ndarray,
    fs: int = SAMPLING_RATE,
) -> np.ndarray:
    """
    Extract the canonical 64-element feature vector from a preprocessed EEG window.

    Parameters
    ----------
    filtered_eeg : np.ndarray
        Array of shape (N_CHANNELS, n_samples).
    fs : int
        Sampling frequency in Hz.

    Returns
    -------
    np.ndarray of shape (64,)
    """
    if filtered_eeg.ndim != 2:
        raise ValueError(f"Expected 2-D array (channels × samples); got {filtered_eeg.shape}")
    if filtered_eeg.shape[0] != N_CHANNELS:
        raise ValueError(f"Expected {N_CHANNELS} channels; got {filtered_eeg.shape[0]}")
    if filtered_eeg.shape[1] < 16:
        raise ValueError(f"Window too short for feature extraction ({filtered_eeg.shape[1]} samples)")

    feature_vector = []

    for ch_idx in range(N_CHANNELS):
        ch_signal = filtered_eeg[ch_idx]

        # 5 Welch band-power features
        for band_name in BAND_ORDER:
            lo, hi = FREQ_BANDS[band_name]
            power = compute_band_power(ch_signal, fs, lo, hi)
            feature_vector.append(power)

        # 3 Statistical features
        feature_vector.append(float(np.mean(ch_signal)))
        feature_vector.append(float(np.var(ch_signal)))
        feature_vector.append(float(np.std(ch_signal)))

    features = np.array(feature_vector, dtype=np.float64)

    if features.shape[0] != TOTAL_FEATURES:
        raise RuntimeError(
            f"Feature count mismatch: expected {TOTAL_FEATURES}, got {features.shape[0]}"
        )
    if not np.all(np.isfinite(features)):
        raise ValueError("Extracted feature vector contains non-finite values (NaN/Inf)")

    return features


def extract_features_with_metadata(
    filtered_eeg: np.ndarray,
    fs: int = SAMPLING_RATE,
) -> Dict[str, Any]:
    """
    Extract 64 canonical features and generate structured visualization metadata.

    Returns
    -------
    dict with:
        features      : np.ndarray (64,)
        n_features    : int (64)
        feature_names : list[str]
        band_powers   : dict channel -> {band: power}
        relative_powers: dict channel -> {band: rel_power}
        heatmap       : list[list[float]] shape (8, 5)
        statistics    : dict channel -> {mean, variance, std}
        proc_time_ms  : float
        status        : str
    """
    t0 = time.perf_counter()

    features = extract_features(filtered_eeg, fs)

    band_powers = {}
    relative_powers = {}
    statistics  = {}
    heatmap     = []
    feature_names = []

    for ch_idx, ch_name in enumerate(CHANNELS):
        offset = ch_idx * FEATURES_PER_CHANNEL
        ch_bands = {}
        heatmap_row = []

        total_band_power = 0.0
        for b_idx, band_name in enumerate(BAND_ORDER):
            val = float(features[offset + b_idx])
            ch_bands[band_name] = val
            heatmap_row.append(val)
            total_band_power += val
            feature_names.append(f"{ch_name}_{band_name}_power")

        band_powers[ch_name] = ch_bands
        heatmap.append(heatmap_row)

        # Relative band power
        rel_dict = {}
        for b_name, b_val in ch_bands.items():
            rel_dict[b_name] = round(b_val / max(total_band_power, 1e-9), 4)
        relative_powers[ch_name] = rel_dict

        # Statistics
        stat_offset = offset + N_BAND_FEATURES
        stat_dict = {
            "mean":     round(float(features[stat_offset]), 6),
            "variance": round(float(features[stat_offset + 1]), 6),
            "std":      round(float(features[stat_offset + 2]), 6),
        }
        statistics[ch_name] = stat_dict
        feature_names.append(f"{ch_name}_mean")
        feature_names.append(f"{ch_name}_variance")
        feature_names.append(f"{ch_name}_std")

    proc_time = (time.perf_counter() - t0) * 1000.0

    return {
        "features":             features,
        "n_features":           int(features.shape[0]),
        "feature_names":        feature_names,
        "band_powers":          band_powers,
        "relative_powers":      relative_powers,
        "relative_band_powers": relative_powers,
        "heatmap":              heatmap,
        "statistics":           statistics,
        "proc_time_ms":         round(proc_time, 3),
        "status":               "completed",
    }


def get_feature_config() -> Dict[str, Any]:
    """Return the formal feature configuration schema for reproducibility."""
    schema = []
    idx = 0
    for ch in CHANNELS:
        for b in BAND_ORDER:
            schema.append({"index": idx, "name": f"{ch}_{b}_power", "type": "spectral_psd", "channel": ch, "band": b})
            idx += 1
        for s in STAT_ORDER:
            schema.append({"index": idx, "name": f"{ch}_{s}", "type": "statistical", "channel": ch, "stat": s})
            idx += 1

    feature_names = [item["name"] for item in schema]

    return {
        "n_features":           TOTAL_FEATURES,
        "n_channels":           N_CHANNELS,
        "channels":             CHANNELS,
        "bands":                {k: list(v) for k, v in FREQ_BANDS.items()},
        "band_order":           BAND_ORDER,
        "stat_order":           STAT_ORDER,
        "features_per_channel":  FEATURES_PER_CHANNEL,
        "schema":               schema,
        "feature_names":        feature_names,
        "description": (
            "Canonical 64-element vector: for each of 8 channels, "
            "5 Welch PSD band powers (delta, theta, alpha, beta, low_gamma) "
            "followed by 3 statistical metrics (mean, variance, standard deviation)."
        ),
    }
