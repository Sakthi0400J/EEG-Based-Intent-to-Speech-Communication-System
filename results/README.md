# results/

Evaluation results and experiment logs are stored here.

## Automatic outputs

When `python app.py` is run, the application:

1. Trains a Random Forest classifier on synthetic EEG data.
2. Evaluates it on a held-out synthetic test set.
3. Saves the model to `models/synthetic_eeg_model.joblib`.
4. Saves the configuration to `models/model_config.json`.

Evaluation metrics are displayed on the Signal Processing page
at `/processing` and are available via `GET /api/evaluation`.

## Important disclaimer

All results in this directory reflect performance on
**artificially constructed signals**. They do not establish
real EEG imagined-speech decoding accuracy.

A separate research evaluation on a validated EEG dataset
would be required to make that claim.
