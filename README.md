# NeuroVoice

**NeuroVoice: A Software-Based Brain-to-Speech Communication System**
*Using Simulated EEG Signals, Machine Learning, and Speech Synthesis*

---

## Project Overview

NeuroVoice is a final-year engineering project prototype demonstrating the complete computational pipeline of a brain-computer interface (BCI) communication system — without requiring any physical EEG hardware.

The system:
1. **Generates** synthetic multichannel EEG-like signals in Python
2. **Filters** them with a Butterworth band-pass filter (SciPy)
3. **Extracts** a 64-element numerical feature vector (frequency-band power + statistics)
4. **Classifies** the features using a trained Random Forest (scikit-learn)
5. **Generates** a natural-language sentence from the predicted class
6. **Speaks** the sentence using the browser's Web Speech API

All three interactive pages share the same simulation session and update in real time via Flask-SocketIO.

---

## Research Disclaimer

> **SIMULATION MODE**: All EEG signals are synthetically generated. The classifier is trained on artificial signal patterns deliberately encoded in the generator. This prototype demonstrates the software pipeline architecture, not real neural speech decoding. It does not establish that EEG signals contain sufficient information to decode imagined words.

---

## Problem Statement

People with severe speech impairments (e.g., advanced ALS) may benefit from brain-computer interface communication aids. However, decoding imagined speech from non-invasive EEG remains an open research problem. This prototype demonstrates the full software architecture with simulated EEG input, making the processing pipeline concrete and evaluable without real participants.

---

## Architecture

```
PYTHON BACKEND (Flask + SocketIO)
         │
   EEG Simulator (NumPy)
         │ synthetic batches @ 25 samples / 100 ms
         ▼
   Signal Preprocessor (SciPy)
         │ Butterworth 1–40 Hz, zero-phase
         ▼
   Feature Extractor (NumPy + SciPy)
         │ 64 features: 5 band-powers + 3 stats × 8 channels
         ▼
   Random Forest Classifier (scikit-learn)
         │ trained on synthetic data (94% accuracy)
         ▼
   Context-Aware Sentence Generator (Local Ollama LLM)
         │ cieloforge/qwen2.5-coder-7b-instruct-spec:latest
         │ + Independent Semantic Validation & Medical Gate
         │ + Deterministic Template Fallback on Offline/Error
         ▼
   Human Confirmation Gate (/communicator)
         │ prevents unconfirmed or erroneous speech output
         ▼
   Browser Speech Synthesis (Web Speech API)
```

All three pages connect to the same backend and display the same simulation state.

---

## The Three Pages

| Page | URL | Purpose |
|------|-----|---------|
| EEG Monitor | `/eeg` | 8 live waveform charts, simulation controls |
| Signal Processing & AI Decoder | `/processing` | Filtering, features, classifier, evaluation |
| NeuroVoice Communicator | `/communicator` | Sentence confirmation and speech synthesis |

---

## Project Structure

```
NeuroVoice/
├── app.py                    # Flask application entry point
├── requirements.txt          # Python dependencies
├── README.md
│
├── templates/
│   ├── eeg.html              # Page 1 — EEG Monitor
│   ├── processing.html       # Page 2 — Signal Processing & AI Decoder
│   └── communicator.html     # Page 3 — Communication Console
│
├── static/
│   └── js/
│       └── socket.io.min.js  # Bundled Socket.IO client (CDN fallback)
│
├── neurovoice/
│   ├── __init__.py           # Package constants (channels, bands, features)
│   ├── simulator.py          # Synthetic EEG generator (noise/speed controls, SQI)
│   ├── preprocessing.py      # Butterworth band-pass filter + spectral comparison
│   ├── features.py           # Feature extraction (64-element vector, relative band powers)
│   ├── decoder.py            # Random Forest + Logistic Regression benchmark
│   ├── sentence_generator.py # Class → sentence mapping (uncertainty handling)
│   └── evaluation.py         # Sklearn metrics + confusion matrix + disclaimers
│
├── models/
│   ├── synthetic_eeg_model.joblib   # Trained classifier (auto-generated)
│   └── model_config.json            # Feature and model configuration
│
├── data/
│   └── README.md             # Placeholder for real EEG datasets
│
├── results/
│   └── README.md
│
└── tests/
    ├── test_api.py                # Flask route & confirmation state machine tests (13 tests)
    ├── test_decoder.py            # Prediction ID, confidence, benchmarks, top features (16 tests)
    ├── test_features.py           # Relative band powers, feature names mapping (16 tests)
    ├── test_pipeline.py           # End-to-end pipeline, uncertain sentence handling (18 tests)
    ├── test_preprocessing.py      # Spectral comparison, passband/stopband selectivity (17 tests)
    ├── test_sentence_generator.py # Local Ollama LLM, semantic validation, safety (20 tests)
    └── test_simulator.py          # Noise, speed, SQI, metadata tests (17 tests)
```

---

## Requirements

- Python 3.11 or later
- Windows 11 (also works on macOS/Linux)
- A modern browser with Web Speech API support (Chrome or Edge recommended)
- No physical EEG device
- No paid API keys
- No internet connection required after package installation

---

## Installation (Windows PowerShell)

### 1. Clone or copy the project

```powershell
cd C:\Users\admin\.gemini\antigravity\scratch
# The project folder is already: NeuroVoice\
```

### 2. Create a virtual environment

```powershell
cd NeuroVoice
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> If you get a script execution policy error, run:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

This installs: Flask, Flask-SocketIO, simple-websocket, NumPy, SciPy, scikit-learn, and Joblib.

---

## Running the Application

```powershell
python app.py
```

On first launch, the application automatically trains the synthetic EEG classifier (takes approximately 10–30 seconds). The model is saved to `models/` and reloaded on subsequent launches.

Once started, open the following URLs in your browser:

| Page | URL |
|------|-----|
| EEG Monitor | http://127.0.0.1:5000/eeg |
| Signal Processing | http://127.0.0.1:5000/processing |
| Communicator | http://127.0.0.1:5000/communicator |

Open all three in separate browser tabs for the full demonstration.

---

## Retraining the Model

To retrain the classifier from scratch (e.g., after changing simulator parameters):

```powershell
python -c "from neurovoice.decoder import EEGDecoder; d = EEGDecoder(); d.train(n_trials_per_class=40, trial_duration=2.0); print('Done')"
```

Or simply delete `models/synthetic_eeg_model.joblib` and restart `app.py`.

---

## Running the Tests

```powershell
pytest tests/ -v
```

Expected: **119 tests pass** (0 failures).

```
tests/test_api.py                — 13 tests (Flask routes, confirmation state machine)
tests/test_decoder.py            — 16 tests (training, inference, benchmarks, uncertainty)
tests/test_features.py           — 16 tests (feature vector, band powers, schema)
tests/test_pipeline.py           — 18 tests (end-to-end, sentence generator, evaluation)
tests/test_preprocessing.py      — 17 tests (filter design, passband/stopband selectivity)
tests/test_sentence_generator.py — 20 tests (Local Ollama, semantic safety, medical rules, mock & live tests)
tests/test_simulator.py          — 17 tests (noise/speed controls, SQI, batch metadata)
```

To run a single test file:

```powershell
pytest tests/test_sentence_generator.py -v
```

---

## Local Language Generation (Ollama Qwen 2.5 7B)

NeuroVoice integrates a local large language model to translate classified neural communication intents into natural, context-aware spoken sentences:

- **Exact Model Tag**: `cieloforge/qwen2.5-coder-7b-instruct-spec:latest` (~6.6 GB)
- **Local Endpoint**: `http://localhost:11434/api/generate` (local HTTP API; zero cloud dependencies, zero external fees)
- **Runtime Environment**: Windows 11 local Ollama engine
- **Temperature**: `0.2` (low temperature to enforce semantic fidelity)

### Verification of Local Model

In a Windows PowerShell terminal, verify that Ollama is active and the model is installed:

```powershell
ollama list
# Should display:
# NAME                                             ID              SIZE      MODIFIED
# cieloforge/qwen2.5-coder-7b-instruct-spec:latest 2a7334474d98    6.6 GB    ...
```

If the Ollama service is stopped, launch it from the Windows Start menu or run:
```powershell
ollama serve
```

### Safety & Semantic Validation Layer

Every output generated by the language model undergoes strict, independent programmatic validation before reaching the user confirmation interface:

1. **Length & Structure**: Must be a single natural sentence under 140 characters and 25 words. Conversational preamble (e.g. "Sure, here is...") is stripped.
2. **Strict Semantic Fidelity**:
   - `WATER`: Must request water or drink; reject negation ("no water") or intent collisions.
   - `HELP`: Must request help or assistance; reject negation ("don't help") or intent collisions.
   - `YES`: Must express positive affirmation ("Yes.", "I agree."); absolute rejection of negative tokens.
   - `NO`: Must express negative disagreement ("No.", "That is not right."); rejection of affirmative tokens.
   - `PAIN`: Must express the presence of pain ("I am experiencing pain.").
3. **Critical Medical Constraints (PAIN Intent)**:
   - Prohibited from inventing anatomical locations (`head`, `chest`, `back`, `stomach`, `leg`, `arm`, etc.).
   - Prohibited from inventing medical diagnoses or causes (`infection`, `surgery`, `cancer`, `injury`, etc.).
   - Prohibited from inventing severity or duration metrics (`excruciating`, `10/10`, `for days`, `since yesterday`).
4. **Deterministic Safe Fallback**:
   - If Ollama is offline, times out (default 6.0s), or produces invalid output after a bounded retry, the system seamlessly uses deterministic templates (`SENTENCE_TEMPLATES`).
   - The application never crashes and never labels fallback output as AI-generated (`generation_source: "fallback"` vs `"local_llm"`).
5. **Uncertainty Gate**:
   - When the classifier confidence falls below threshold (`< 0.40`), LLM inference is bypassed entirely. The cautious prompt `"Prediction uncertain — please confirm or retry."` is emitted with speech suppressed (`allowed_to_speak: False`).
6. **Measured Latency**:
   - Random Forest Classifier: `< 3 ms`
   - Local Ollama Generation: `2.5 - 3.8 s` (warm), `~8 s` (initial cold weight load)
   - Semantic Output Validation: `< 1 ms`
   - Non-blocking execution prevents pipeline operations from freezing the Flask-SocketIO event loop or dropping live EEG batches.

---

## Demonstration Walkthrough

1. Open all three pages in separate browser tabs.
2. On the EEG Monitor (`/eeg`), select a simulated intent (e.g., **WATER**).
3. Click **▶ Start Simulation**.
4. Observe the eight waveforms updating on the EEG Monitor.
5. Switch to the Signal Processing page (`/processing`) — the same signal appears there, filtered and transformed into features, with a classifier prediction.
6. Switch to the Communicator (`/communicator`) — the predicted class and generated sentence appear.
7. Click **✓ Confirm & Speak** to hear the sentence.
8. Change the simulated intent on the EEG Monitor and observe all three pages update.

---

## Data Flow

```
User selects intent → EEGSimulator.generate_batch()
                    → SocketIO eeg_update → EEG Monitor waveforms

Every second:
  get_buffer() → SignalPreprocessor.process()
              → extract_features_with_metadata()
              → EEGDecoder.predict()
              → SentenceGenerator.generate()
              → SocketIO events → all three pages update
```

---

## Feature Vector Layout

Each feature vector has **64 elements**: 8 channels × 8 features per channel.

Per channel, in order:
1. Delta band power (1–4 Hz) — Welch PSD mean
2. Theta band power (4–8 Hz)
3. Alpha band power (8–13 Hz)
4. Beta band power (13–30 Hz)
5. Low-gamma band power (30–40 Hz)
6. Signal mean
7. Signal variance
8. Signal standard deviation

The same function (`extract_features`) is used for both training and inference.

---

## Socket.IO Events

| Event | Direction | Payload |
|-------|-----------|---------|
| `eeg_update` | Server → Clients | batch, channels, sample_count, duration, intent |
| `signal_update` | Server → Clients | raw, filtered, config, proc_time, duration |
| `feature_update` | Server → Clients | n_features, band_powers, heatmap, statistics |
| `decoder_update` | Server → Clients | predicted_class, scores, inference_time_ms, mode |
| `sentence_update` | Server → Clients | sentence, confirmation_status, is_fallback |
| `simulation_status` | Server → Clients | status, intent, sampling_rate |
| `processing_update` | Server → Clients | status, seq |
| `evaluation_update` | Server → Clients | accuracy, f1_macro, confusion_matrix |
| `error_update` | Server → Clients | stage, message |
| `request_state` | Client → Server | (empty — triggers state refresh) |

---

## API Endpoints

| Method | Route | Purpose |
|--------|-------|---------|
| GET | `/eeg` | Serve EEG Monitor page |
| GET | `/processing` | Serve Signal Processing page |
| GET | `/communicator` | Serve Communicator page |
| GET | `/api/health` | System health check and diagnostics |
| GET | `/api/status` | Current system status (JSON) |
| GET | `/api/stream/eeg` | HTTP polling fallback for live waveforms |
| GET | `/api/processing/latest` | Latest DSP, ML, and pipeline trace outputs |
| GET | `/api/evaluation` | Classifier evaluation metrics |
| GET | `/api/export/evaluation` | Download evaluation report as JSON |
| POST | `/api/simulation/start` | Start simulation |
| POST | `/api/simulation/pause` | Pause simulation |
| POST | `/api/simulation/resume` | Resume simulation |
| POST | `/api/simulation/reset` | Reset simulation |
| POST | `/api/simulation/intent` | Change simulated intent `{"intent":"HELP"}` |
| POST | `/api/simulation/noise` | Set noise scale `{"noise_scale": 1.5}` |
| POST | `/api/simulation/speed` | Set speed factor `{"speed_factor": 2.0}` |
| POST | `/api/processing/run` | Manually trigger processing pipeline |
| POST | `/api/communicator/confirm` | Confirm pending sentence (with `prediction_id`) |
| POST | `/api/communicator/reject` | Reject pending sentence |

---

## Troubleshooting

**"Address already in use" / port 5000 conflict**
```powershell
# Find and stop the process using port 5000
netstat -ano | findstr :5000
taskkill /PID <pid> /F
```

**Speech synthesis does not work**
- Use Chrome or Edge (Firefox has limited Web Speech API support)
- Ensure browser audio is not muted
- Speech requires a user gesture — click "Confirm & Speak" after a prediction appears

**Model not found at startup**
- The model trains automatically on first launch
- If training fails, check that scikit-learn and numpy are installed correctly

**Charts not updating**
- Check the browser console for WebSocket errors
- Ensure the Flask server is running (`python app.py`)
- Reload the page — it will reconnect and receive the current state

**Slow feature extraction**
- The pipeline processes a 2-second window every ~1 second
- On slow machines, the processing interval may stretch; this is expected

---

## Research Limitations

This prototype demonstrates:
- ✅ A complete EEG processing software pipeline
- ✅ Real digital signal filtering (SciPy Butterworth)
- ✅ Numerical feature extraction (Welch PSD + statistics)
- ✅ A trained classifier on synthetic data
- ✅ Real-time synchronization across three browser pages
- ✅ Audible speech synthesis from decoded output

This prototype does **not** demonstrate:
- ❌ Reliable decoding of imagined words from real EEG
- ❌ Clinical effectiveness for ALS or other patients
- ❌ Generalization to unseen individuals
- ❌ A validated medical communication device

---

## Future Improvements

1. **Real EEG dataset integration** — Load and evaluate on an open EEG dataset (e.g., BCI Competition IV, PhysioNet)
2. **Deep learning decoder** — Replace Random Forest with an EEGNet or transformer-based model
3. **Improved language generation** — Use a local language model (e.g., Ollama) for multi-keyword sentence composition
4. **Streaming filter** — Replace windowed `filtfilt` with a causal IIR filter for genuine real-time operation
5. **Artefact rejection** — Add eye-blink and muscle artefact detection
6. **Additional channels** — Extend to 32 or 64 channels with a realistic montage
7. **REST API for research** — Expose processed features as a JSON API for external analysis

---

## Acknowledgements

This project was developed as a final-year engineering prototype.
All EEG signals are synthetically generated. No participant data was used.
The system is not a medical device and is not suitable for clinical use.
