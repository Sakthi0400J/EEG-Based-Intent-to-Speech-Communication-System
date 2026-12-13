# data/

This directory is reserved for real EEG datasets if you later extend
the project beyond synthetic data.

## Current status

No datasets are included in the initial release. The application uses
only synthetically generated EEG signals.

## If you add real EEG data

1. Place raw EEG recordings here (e.g., BDF, EDF, or FIF format).
2. Document the dataset source, participant information, and licence.
3. Follow applicable ethical requirements and consent procedures.
4. Add a dataset-specific preprocessing configuration.
5. Do not commit participant data to version control.

## Note on synthetic data

The current implementation generates all EEG signals using NumPy.
The synthetic generator deliberately encodes artificial class
differences to demonstrate the processing pipeline. It does not
reproduce real physiological EEG characteristics.
