"""
simulator.py — Synthetic multichannel EEG generator for NeuroVoice.

Generates continuous, class-dependent EEG-like signals using NumPy.
Each simulated class has a distinct frequency-band power profile with
added noise and variation so the classifier cannot simply memorise a
fixed waveform.

IMPORTANT: These are artificially-constructed signal profiles.
They are not known physiological signatures of imagined words.
"""

import threading
import time
import uuid
import numpy as np
from typing import Optional, Dict, Any, Tuple

from neurovoice import (
    CLASSES, CHANNELS, SAMPLING_RATE,
    N_CHANNELS, FREQ_BANDS,
)

# ---------------------------------------------------------------------------
# Class-specific frequency-band power profiles
# Each entry is a dict: band_name -> (amplitude_mean, amplitude_std)
# Controlled overlap and realistic harmonic variations are engineered
# so the classifier solves a non-trivial classification problem.
# ---------------------------------------------------------------------------
CLASS_PROFILES: Dict[str, Dict[str, Tuple[float, float]]] = {
    "WATER": {
        "delta": (0.45, 0.12), "theta": (0.60, 0.14), "alpha": (1.35, 0.22),
        "beta":  (0.85, 0.18), "low_gamma": (0.40, 0.12),
    },
    "HELP": {
        "delta": (0.80, 0.18), "theta": (1.10, 0.22), "alpha": (0.55, 0.14),
        "beta":  (1.45, 0.25), "low_gamma": (0.65, 0.15),
    },
    "YES": {
        "delta": (0.50, 0.12), "theta": (0.75, 0.15), "alpha": (1.05, 0.20),
        "beta":  (0.70, 0.14), "low_gamma": (0.95, 0.22),
    },
    "NO": {
        "delta": (1.05, 0.22), "theta": (0.50, 0.12), "alpha": (0.75, 0.16),
        "beta":  (0.60, 0.14), "low_gamma": (0.35, 0.10),
    },
    "PAIN": {
        "delta": (0.70, 0.16), "theta": (1.25, 0.25), "alpha": (0.45, 0.12),
        "beta":  (1.65, 0.28), "low_gamma": (0.80, 0.18),
    },
}

# Representative frequencies within each band (Hz)
BAND_FREQS: Dict[str, list[float]] = {
    "delta":     [1.5, 2.5, 3.5],
    "theta":     [4.5, 5.5, 6.5, 7.5],
    "alpha":     [9.0, 10.0, 11.0, 12.0],
    "beta":      [15.0, 18.0, 22.0, 26.0, 28.0],
    "low_gamma": [32.0, 35.0, 38.0],
}


class EEGSimulator:
    """
    Continuously generates synthetic, multichannel EEG-like data.

    Parameters
    ----------
    sampling_rate : int
        Samples per second per channel (default 250 Hz).
    batch_size : int
        Samples per channel per broadcast batch (default 25).
    random_seed : int
        Seed for reproducibility (default 42).
    """

    def __init__(
        self,
        sampling_rate: int = SAMPLING_RATE,
        batch_size: int = 25,
        random_seed: int = 42,
        noise_scale: float = 1.0,
        speed_factor: float = 1.0,
    ) -> None:
        self.sampling_rate = sampling_rate
        self.batch_size = batch_size
        self.random_seed = random_seed

        self._rng = np.random.default_rng(random_seed)
        self._lock = threading.Lock()

        # Session / experiment tracking
        self._experiment_id = f"exp_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        self._trial_counter = 0

        # Simulation state
        self._running = False
        self._paused = False
        self._selected_intent: str = "WATER"
        self._sample_count: int = 0
        self._batch_seq: int = 0
        self._start_time: Optional[float] = None
        self._pause_time: Optional[float] = None
        self._elapsed_before_pause: float = 0.0

        # Runtime tuning parameters
        self._noise_scale: float = float(np.clip(noise_scale, 0.0, 5.0))
        self._speed_factor: float = float(np.clip(speed_factor, 0.25, 4.0))

        # Per-channel phase offsets (distinct across channels)
        self._channel_phases = self._rng.uniform(0, 2 * np.pi, N_CHANNELS)

        # Rolling buffer: N_CHANNELS × buffer_samples
        self._buffer_duration = 10.0  # seconds
        self._buffer_size = int(self._buffer_duration * sampling_rate)
        self._buffer: np.ndarray = np.zeros((N_CHANNELS, self._buffer_size))

        # Continuous time axis (seconds)
        self._t_offset: float = 0.0

        # Callback invoked with each batch
        self._batch_callback = None

        # Worker thread
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Public Configuration API
    # ------------------------------------------------------------------

    @property
    def experiment_id(self) -> str:
        with self._lock:
            return self._experiment_id

    @property
    def noise_scale(self) -> float:
        with self._lock:
            return self._noise_scale

    def set_noise_scale(self, scale: float) -> None:
        """Set noise multiplier (clamped between 0.0 and 5.0)."""
        with self._lock:
            self._noise_scale = float(np.clip(scale, 0.0, 5.0))

    @property
    def speed_factor(self) -> float:
        with self._lock:
            return self._speed_factor

    def set_speed_factor(self, factor: float) -> None:
        """Set simulation speed multiplier (clamped between 0.25 and 4.0)."""
        with self._lock:
            self._speed_factor = float(np.clip(factor, 0.25, 4.0))

    def set_batch_callback(self, callback) -> None:
        self._batch_callback = callback

    def set_intent(self, intent: str) -> None:
        intent_clean = intent.strip().upper()
        if intent_clean not in CLASSES:
            raise ValueError(f"Unknown intent: {intent!r}. Valid classes: {CLASSES}")
        with self._lock:
            if self._selected_intent != intent_clean:
                self._selected_intent = intent_clean
                self._trial_counter += 1

    def get_intent(self) -> str:
        with self._lock:
            return self._selected_intent

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._paused = False
            self._start_time = time.time()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def pause(self) -> None:
        with self._lock:
            if self._running and not self._paused:
                self._paused = True
                self._pause_time = time.time()

    def resume(self) -> None:
        with self._lock:
            if self._running and self._paused:
                if self._pause_time is not None:
                    self._elapsed_before_pause += time.time() - self._pause_time
                self._paused = False
                self._pause_time = None

    def reset(self) -> None:
        with self._lock:
            self._running = False
            self._paused = False
            self._sample_count = 0
            self._batch_seq = 0
            self._trial_counter = 0
            self._start_time = None
            self._pause_time = None
            self._elapsed_before_pause = 0.0
            self._t_offset = 0.0
            self._buffer = np.zeros((N_CHANNELS, self._buffer_size))
            self._rng = np.random.default_rng(self.random_seed)
            self._channel_phases = self._rng.uniform(0, 2 * np.pi, N_CHANNELS)
            self._experiment_id = f"exp_{int(time.time())}_{uuid.uuid4().hex[:6]}"

    def stop(self) -> None:
        with self._lock:
            self._running = False

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running and not self._paused

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def sample_count(self) -> int:
        with self._lock:
            return self._sample_count

    @property
    def duration(self) -> float:
        """Elapsed simulation time in seconds."""
        with self._lock:
            if self._start_time is None:
                return 0.0
            if self._paused and self._pause_time is not None:
                return self._elapsed_before_pause + (self._pause_time - self._start_time)
            return self._elapsed_before_pause + (time.time() - self._start_time)

    def get_buffer(self) -> np.ndarray:
        """Return a copy of the rolling signal buffer (N_CHANNELS × buffer_size)."""
        with self._lock:
            return self._buffer.copy()

    # ------------------------------------------------------------------
    # Synthetic Signal Quality Index (SQI)
    # ------------------------------------------------------------------

    def compute_signal_quality(self, window: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Evaluate synthetic signal health metrics over the recent buffer window.

        Returns synthetic indicators:
          - is_finite: whether all values are numbers
          - clipping_count: samples exceeding physiological dynamic range (> 6.0 uV in sim space)
          - noise_floor_ratio: estimated high-frequency / total energy ratio
          - sqi_percent: composite synthetic signal quality index (0-100%)
          - rating: 'EXCELLENT' | 'GOOD' | 'FAIR' | 'POOR'
        """
        if window is None:
            buf = self.get_buffer()
            # Look at last 2 seconds
            n = min(buf.shape[1], int(2.0 * self.sampling_rate))
            window = buf[:, -n:] if n > 0 else buf

        if window.size == 0 or not np.all(np.isfinite(window)):
            return {
                "is_finite": False,
                "clipping_count": 0,
                "noise_ratio": 1.0,
                "sqi_percent": 0.0,
                "rating": "POOR",
            }

        # Check clipping against synthetic maximum amplitude (+/- 6.0 standard units)
        clip_threshold = 6.0
        clipping_samples = int(np.sum(np.abs(window) > clip_threshold))

        # Variance and noise estimation
        total_var = float(np.mean(np.var(window, axis=1)))
        diff_var = float(np.mean(np.var(np.diff(window, axis=1), axis=1))) if window.shape[1] > 1 else 0.0
        noise_ratio = float(np.clip(diff_var / (2.0 * max(total_var, 1e-6)), 0.0, 1.0))

        # Composite quality score
        penalty_noise = min(40.0, noise_ratio * 35.0 * self.noise_scale)
        penalty_clip = min(40.0, (clipping_samples / max(window.size, 1)) * 5000.0)
        sqi = max(5.0, min(100.0, 100.0 - penalty_noise - penalty_clip))

        if sqi >= 90.0:
            rating = "EXCELLENT"
        elif sqi >= 75.0:
            rating = "GOOD"
        elif sqi >= 60.0:
            rating = "FAIR"
        else:
            rating = "POOR"

        return {
            "is_finite": True,
            "clipping_count": clipping_samples,
            "noise_ratio": round(noise_ratio, 3),
            "sqi_percent": round(sqi, 1),
            "rating": rating,
        }

    def compute_sqi(self, window: Optional[np.ndarray] = None) -> float:
        """Helper returning just the synthetic SQI percent float (0-100%)."""
        return float(self.compute_signal_quality(window)["sqi_percent"])

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            if self._running and self._paused:
                status = "paused"
            elif self._running:
                status = "running"
            else:
                status = "stopped"
            intent = self._selected_intent
            sc = self._sample_count
            b_seq = self._batch_seq
            exp_id = self._experiment_id
            noise_sc = self._noise_scale
            spd = self._speed_factor

        sqi = self.compute_signal_quality()

        return {
            "status": status,
            "selected_intent": intent,
            "sample_count": sc,
            "batch_seq": b_seq,
            "experiment_id": exp_id,
            "noise_scale": noise_sc,
            "speed_factor": spd,
            "sqi": sqi["sqi_percent"],
            "duration": round(self.duration, 2),
            "sampling_rate": self.sampling_rate,
            "channel_count": N_CHANNELS,
            "channels": CHANNELS,
            "buffer_duration": self._buffer_duration,
            "signal_quality": sqi,
        }

    # ------------------------------------------------------------------
    # Signal generation core
    # ------------------------------------------------------------------

    def generate_batch(
        self,
        intent: str,
        n_samples: int,
        t_start: float,
        noise_scale: Optional[float] = None,
    ) -> np.ndarray:
        """
        Generate one batch of EEG-like data with realistic spectral harmonics.

        Parameters
        ----------
        intent : str
            The current simulated communication class.
        n_samples : int
            Number of time samples per channel.
        t_start : float
            Starting time offset in seconds (for continuous phase continuity).
        noise_scale : float, optional
            Multiplier for synthetic noise. Defaults to self.noise_scale.

        Returns
        -------
        np.ndarray of shape (N_CHANNELS, n_samples)
        """
        if noise_scale is None:
            noise_scale = self._noise_scale

        profile = CLASS_PROFILES.get(intent, CLASS_PROFILES["WATER"])
        t = np.linspace(t_start, t_start + n_samples / self.sampling_rate, n_samples, endpoint=False)
        signal = np.zeros((N_CHANNELS, n_samples))

        for ch_idx in range(N_CHANNELS):
            ch_phase = self._channel_phases[ch_idx]
            ch_signal = np.zeros(n_samples)

            for band_name, (amp_mean, amp_std) in profile.items():
                # Amplitude variation per batch
                amp = max(0.04, float(self._rng.normal(amp_mean, amp_std)))
                # Harmonic superposition within band
                for freq in BAND_FREQS[band_name]:
                    phase_jitter = float(self._rng.uniform(-0.25, 0.25))
                    ch_signal += amp * np.sin(2 * np.pi * freq * t + ch_phase + phase_jitter)

            # Physiological baseline wander (respiratory / slow-drift 0.1 - 0.4 Hz)
            drift_freq = float(self._rng.uniform(0.1, 0.35))
            drift_amp = float(self._rng.uniform(0.08, 0.25))
            ch_signal += drift_amp * np.sin(2 * np.pi * drift_freq * t + ch_phase)

            # Add Gaussian noise scaled by noise_scale
            noise_std = (0.18 + 0.06 * float(self._rng.random())) * noise_scale
            ch_signal += self._rng.normal(0, noise_std, n_samples)

            signal[ch_idx] = ch_signal

        return signal

    # ------------------------------------------------------------------
    # Worker thread
    # ------------------------------------------------------------------

    def _worker(self) -> None:
        """Background thread: generates batches and triggers the registered callback."""
        base_interval = self.batch_size / self.sampling_rate  # seconds between batches

        while True:
            with self._lock:
                running = self._running
                paused = self._paused
                intent = self._selected_intent
                t_offset = self._t_offset
                noise_sc = self._noise_scale
                speed = self._speed_factor
                exp_id = self._experiment_id
                tr_id = self._trial_counter

            if not running:
                break
            if paused:
                time.sleep(0.05)
                continue

            t0 = time.time()

            # Generate batch
            batch = self.generate_batch(intent, self.batch_size, t_offset, noise_scale=noise_sc)

            with self._lock:
                if not self._running or self._paused:
                    continue
                # Update rolling buffer
                self._buffer = np.roll(self._buffer, -self.batch_size, axis=1)
                self._buffer[:, -self.batch_size:] = batch
                self._sample_count += self.batch_size
                self._batch_seq += 1
                self._t_offset += self.batch_size / self.sampling_rate
                sc = self._sample_count
                b_seq = self._batch_seq
                t_off = self._t_offset

            # Build rich batch metadata
            metadata = {
                "experiment_id": exp_id,
                "trial_id": tr_id,
                "batch_seq": b_seq,
                "timestamp": time.time(),
                "sampling_rate": self.sampling_rate,
                "channels": CHANNELS,
                "sample_count": sc,
                "duration": round(t_off, 3),
                "intent": intent,
                "noise_scale": noise_sc,
            }

            # Fire callback outside the lock
            if self._batch_callback:
                try:
                    self._batch_callback(batch, intent, sc, t_off, metadata)
                except Exception:
                    pass

            # Sleep adjusted for speed_factor
            elapsed = time.time() - t0
            effective_interval = base_interval / max(speed, 0.1)
            sleep_time = max(0.0, effective_interval - elapsed)
            time.sleep(sleep_time)

    # ------------------------------------------------------------------
    # Synthetic dataset generation (for training and evaluation)
    # ------------------------------------------------------------------

    def generate_dataset(
        self,
        n_trials_per_class: int = 40,
        trial_duration: float = 2.0,
        random_seed: int = 42,
        noise_scale: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate independent training and test EEG datasets.

        Trials are generated as independent blocks to prevent data leakage.

        Returns
        -------
        X_train : (n_train_trials, N_CHANNELS, n_samples)
        y_train : (n_train_trials,) int class labels
        X_test  : (n_test_trials, N_CHANNELS, n_samples)
        y_test  : (n_test_trials,) int class labels
        """
        rng = np.random.default_rng(random_seed)
        n_samples = int(trial_duration * self.sampling_rate)
        n_train = int(n_trials_per_class * 0.75)
        n_test  = n_trials_per_class - n_train

        X_train_list, y_train_list = [], []
        X_test_list,  y_test_list  = [], []

        for class_idx, class_name in enumerate(CLASSES):
            profile = CLASS_PROFILES[class_name]
            t_start = 0.0

            # Training set (independent trials)
            for _ in range(n_train):
                trial = self._generate_trial(profile, n_samples, t_start, rng, noise_scale)
                X_train_list.append(trial)
                y_train_list.append(class_idx)
                t_start += trial_duration + rng.uniform(0.2, 0.6)

            # Test set (independent trials with distinct phase seed)
            for _ in range(n_test):
                trial = self._generate_trial(profile, n_samples, t_start, rng, noise_scale)
                X_test_list.append(trial)
                y_test_list.append(class_idx)
                t_start += trial_duration + rng.uniform(0.2, 0.6)

        X_train = np.array(X_train_list, dtype=np.float64)
        y_train = np.array(y_train_list, dtype=int)
        X_test  = np.array(X_test_list,  dtype=np.float64)
        y_test  = np.array(y_test_list,  dtype=int)

        # Shuffle within splits independently
        train_perm = rng.permutation(len(y_train))
        test_perm  = rng.permutation(len(y_test))

        return X_train[train_perm], y_train[train_perm], X_test[test_perm], y_test[test_perm]

    def _generate_trial(
        self,
        profile: dict,
        n_samples: int,
        t_start: float,
        rng: np.random.Generator,
        noise_scale: float = 1.0,
    ) -> np.ndarray:
        """Generate a single trial block (N_CHANNELS, n_samples)."""
        t = np.linspace(t_start, t_start + n_samples / self.sampling_rate, n_samples, endpoint=False)
        trial = np.zeros((N_CHANNELS, n_samples))
        phases = rng.uniform(0, 2 * np.pi, N_CHANNELS)

        for ch_idx in range(N_CHANNELS):
            ch_signal = np.zeros(n_samples)
            for band_name, (amp_mean, amp_std) in profile.items():
                amp = max(0.04, float(rng.normal(amp_mean, amp_std)))
                for freq in BAND_FREQS[band_name]:
                    phase_jitter = float(rng.uniform(-0.25, 0.25))
                    ch_signal += amp * np.sin(2 * np.pi * freq * t + phases[ch_idx] + phase_jitter)
            drift_amp = float(rng.uniform(0.08, 0.25))
            drift_freq = float(rng.uniform(0.1, 0.35))
            ch_signal += drift_amp * np.sin(2 * np.pi * drift_freq * t + phases[ch_idx])
            noise_std = (0.18 + 0.06 * float(rng.random())) * noise_scale
            ch_signal += rng.normal(0, noise_std, n_samples)
            trial[ch_idx] = ch_signal

        return trial
