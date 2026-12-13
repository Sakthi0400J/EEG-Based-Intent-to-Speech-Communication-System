"""
preprocessing.py — EEG signal preprocessing for NeuroVoice.

Implements a digital Butterworth band-pass filter using SciPy.
Designed for rolling-window processing of continuously
generated synthetic EEG signals.

IMPORTANT SCIENTIFIC NOTE:
The primary implementation uses scipy.signal.filtfilt (forward-backward
zero-phase digital filtering). This processes an offline or rolling window
and uses both past and future samples within that window to achieve zero phase
distortion. It is not a zero-latency strictly causal streaming filter.
"""

import time
import numpy as np
from scipy import signal as scipy_signal
from typing import Tuple, Dict, Any

from neurovoice import SAMPLING_RATE, N_CHANNELS

# Default filter configuration
DEFAULT_LOWCUT  = 1.0    # Hz (rejects DC and low-frequency baseline drift)
DEFAULT_HIGHCUT = 40.0   # Hz (rejects high-frequency muscle / electrical noise)
DEFAULT_ORDER   = 4      # 4th-order Butterworth (24 dB/octave roll-off)


def design_bandpass_filter(
    lowcut: float = DEFAULT_LOWCUT,
    highcut: float = DEFAULT_HIGHCUT,
    fs: int = SAMPLING_RATE,
    order: int = DEFAULT_ORDER,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Design a Butterworth band-pass filter.

    Parameters
    ----------
    lowcut : float
        Lower cutoff frequency in Hz.
    highcut : float
        Upper cutoff frequency in Hz.
    fs : int
        Sampling frequency in Hz.
    order : int
        Filter order.

    Returns
    -------
    b, a : ndarray
        Numerator (b) and denominator (a) filter polynomial coefficients.
    """
    nyq = fs / 2.0

    if lowcut <= 0:
        raise ValueError(f"lowcut must be > 0 Hz; got {lowcut}")
    if highcut >= nyq:
        raise ValueError(
            f"highcut must be < Nyquist ({nyq} Hz); got {highcut}"
        )
    if lowcut >= highcut:
        raise ValueError(
            f"lowcut ({lowcut}) must be less than highcut ({highcut})"
        )
    if order < 1:
        raise ValueError(f"Filter order must be >= 1; got {order}")

    low  = lowcut  / nyq
    high = highcut / nyq
    b, a = scipy_signal.butter(order, [low, high], btype="band")
    return b, a


def validate_eeg_array(
    eeg: np.ndarray,
    expected_channels: int = N_CHANNELS,
) -> None:
    """
    Validate that the EEG array has the expected shape, dimension, and finite values.

    Parameters
    ----------
    eeg : np.ndarray
        Array of shape (n_channels, n_samples).
    expected_channels : int
        Expected number of channels (default 8).
    """
    if not isinstance(eeg, np.ndarray):
        raise TypeError(f"Expected numpy ndarray, got {type(eeg).__name__}")
    if eeg.ndim != 2:
        raise ValueError(
            f"EEG array must be 2-D (channels × samples); got shape {eeg.shape}"
        )
    if eeg.shape[0] != expected_channels:
        raise ValueError(
            f"Expected {expected_channels} channels; got {eeg.shape[0]}"
        )
    if eeg.shape[1] < 2:
        raise ValueError(
            f"EEG array must have at least 2 samples; got {eeg.shape[1]}"
        )
    if not np.all(np.isfinite(eeg)):
        raise ValueError("EEG array contains non-finite values (NaN or Inf)")


def apply_bandpass_filter(
    eeg: np.ndarray,
    b: np.ndarray,
    a: np.ndarray,
) -> np.ndarray:
    """
    Apply zero-phase Butterworth band-pass filter to a 2D multichannel EEG window.

    Uses scipy.signal.filtfilt along the time axis (axis=1).

    Parameters
    ----------
    eeg : np.ndarray
        Shape (n_channels, n_samples).
    b, a : np.ndarray
        Filter coefficients from design_bandpass_filter.

    Returns
    -------
    filtered : np.ndarray
        Filtered EEG array of the identical shape.
    """
    validate_eeg_array(eeg)

    # filtfilt requires signal length > padlen
    padlen = 3 * max(len(a), len(b))
    if eeg.shape[1] <= padlen:
        raise ValueError(
            f"Signal window ({eeg.shape[1]} samples) is too short for filter "
            f"(need > {padlen} samples). Increase window length."
        )

    filtered = scipy_signal.filtfilt(b, a, eeg, axis=1)

    if not np.all(np.isfinite(filtered)):
        raise ValueError("Filtering produced non-finite values. Check filter design.")

    return filtered


def compute_spectral_comparison(
    raw_1d: np.ndarray,
    filtered_1d: np.ndarray,
    fs: int = SAMPLING_RATE,
) -> Dict[str, Any]:
    """
    Compute frequency-domain PSD before and after filtering for visual validation.

    Returns
    -------
    dict with keys:
        freqs, frequencies, raw_psd, filtered_psd, raw_psd_db, filtered_psd_db, band_attenuation_db
    """
    from scipy.signal import welch

    # If 2D, extract representative channel
    r = raw_1d[4] if raw_1d.ndim == 2 else raw_1d
    f = filtered_1d[4] if filtered_1d.ndim == 2 else filtered_1d

    nperseg = min(256, len(r))
    freqs, psd_raw = welch(r, fs=fs, nperseg=nperseg)
    _, psd_filt = welch(f, fs=fs, nperseg=nperseg)

    # Focus on 0 to 60 Hz for research visualization
    mask = freqs <= 60.0
    f_sub = freqs[mask]
    r_sub = psd_raw[mask]
    f_filt_sub = psd_filt[mask]

    r_db = 10.0 * np.log10(np.maximum(r_sub, 1e-12))
    filt_db = 10.0 * np.log10(np.maximum(f_filt_sub, 1e-12))

    stopband = (f_sub < 1.0) | (f_sub > 40.0)
    attenuation_db = float(np.mean(r_db[stopband] - filt_db[stopband])) if np.any(stopband) else 0.0

    f_list = [round(float(x), 1) for x in f_sub]
    r_list = [round(float(x), 6) for x in r_sub]
    filt_list = [round(float(x), 6) for x in f_filt_sub]
    r_db_list = [round(float(x), 2) for x in r_db]
    filt_db_list = [round(float(x), 2) for x in filt_db]

    return {
        "freqs": f_list,
        "frequencies": f_list,
        "raw_psd": r_list,
        "filtered_psd": filt_list,
        "raw_psd_db": r_db_list,
        "filtered_psd_db": filt_db_list,
        "band_attenuation_db": round(attenuation_db, 2),
    }


class SignalPreprocessor:
    """
    Manages the preprocessing pipeline for incoming multichannel EEG windows.

    Parameters
    ----------
    lowcut, highcut : float
        Filter passband boundaries in Hz.
    fs : int
        Sampling frequency in Hz.
    order : int
        Butterworth filter order.
    """

    def __init__(
        self,
        lowcut: float = DEFAULT_LOWCUT,
        highcut: float = DEFAULT_HIGHCUT,
        fs: int = SAMPLING_RATE,
        order: int = DEFAULT_ORDER,
    ) -> None:
        self.lowcut  = lowcut
        self.highcut = highcut
        self.fs      = fs
        self.order   = order

        self.b, self.a = design_bandpass_filter(lowcut, highcut, fs, order)

    def process(self, eeg_window: np.ndarray) -> Dict[str, Any]:
        """
        Preprocess a raw EEG window and compute spectral comparison metadata.

        Parameters
        ----------
        eeg_window : np.ndarray
            Shape (n_channels, n_samples).

        Returns
        -------
        dict with keys:
            raw, filtered, n_samples, n_channels, duration, config,
            proc_time, spectral_comparison (representative channel), status
        """
        t0 = time.perf_counter()
        validate_eeg_array(eeg_window)
        raw = eeg_window.copy()

        filtered = apply_bandpass_filter(raw, self.b, self.a)
        proc_time = (time.perf_counter() - t0) * 1000.0  # ms

        # Representative channel C3 (index 4) for spectral comparison
        c3_idx = min(4, raw.shape[0] - 1)
        spec_comp = compute_spectral_comparison(raw[c3_idx], filtered[c3_idx], self.fs)

        return {
            "raw":                 raw,
            "filtered":            filtered,
            "n_samples":           raw.shape[1],
            "n_channels":          raw.shape[0],
            "duration":            round(raw.shape[1] / self.fs, 3),
            "config": {
                "lowcut":          self.lowcut,
                "highcut":         self.highcut,
                "sampling_rate":   self.fs,
                "order":           self.order,
                "method":          "zero-phase Butterworth (filtfilt)",
                "causality_note":  "Offline/windowed zero-phase filter; latency equals window duration (2.0s)",
            },
            "spectral_comparison": spec_comp,
            "proc_time":           round(proc_time, 3),
            "status":              "completed",
        }

    def compute_spectral_comparison(
        self,
        raw: np.ndarray,
        filtered: np.ndarray,
    ) -> Dict[str, Any]:
        """Compute frequency-domain PSD comparison using instance sampling rate."""
        return compute_spectral_comparison(raw, filtered, self.fs)

    def get_config(self) -> Dict[str, Any]:
        return {
            "lowcut":         self.lowcut,
            "highcut":        self.highcut,
            "sampling_rate":  self.fs,
            "order":          self.order,
            "filter_type":    "Butterworth Bandpass",
            "method":         "scipy.signal.filtfilt (zero-phase forward-backward)",
            "window_latency": f"{2.0} s",
        }
