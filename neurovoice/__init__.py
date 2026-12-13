"""
NeuroVoice: A Software-Based Brain-to-Speech Communication System
Using Simulated EEG Signals, Machine Learning, and Speech Synthesis.

All EEG data in this package is synthetically generated.
No physical EEG device is required or supported.
"""

__version__ = "1.0.0"
__author__ = "NeuroVoice Research Prototype"

CLASSES = ["WATER", "HELP", "YES", "NO", "PAIN"]
CHANNELS = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "O1", "O2"]
SAMPLING_RATE = 250  # Hz
N_CHANNELS = len(CHANNELS)
N_CLASSES = len(CLASSES)

FREQ_BANDS = {
    "delta":     (1.0,  4.0),
    "theta":     (4.0,  8.0),
    "alpha":     (8.0,  13.0),
    "beta":      (13.0, 30.0),
    "low_gamma": (30.0, 40.0),
}

STAT_FEATURES = ["mean", "variance", "std"]
N_BAND_FEATURES = len(FREQ_BANDS)      # 5
N_STAT_FEATURES = len(STAT_FEATURES)   # 3
# Per channel: 5 band-power + 3 statistical = 8
# Total: 8 channels × 8 features = 64
FEATURES_PER_CHANNEL = N_BAND_FEATURES + N_STAT_FEATURES
TOTAL_FEATURES = N_CHANNELS * FEATURES_PER_CHANNEL  # 64
