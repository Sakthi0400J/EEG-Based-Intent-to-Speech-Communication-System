"""
app.py — NeuroVoice Flask application.

Provides the unified real-time backend that:
  • Serves the three core research dashboards (/eeg, /processing, /communicator)
  • Coordinates the continuous 8-channel EEG simulator worker thread
  • Executes the real-time DSP preprocessing and feature-extraction pipeline
  • Evaluates the Random Forest classifier with confidence bounds
  • Manages a safe human-in-the-loop confirmation state machine
  • Exposes discrete REST APIs and low-latency Socket.IO broadcasts
"""

import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from flask import Flask, jsonify, render_template, request, make_response
from flask_socketio import SocketIO, emit

from neurovoice import CLASSES, CHANNELS, SAMPLING_RATE, TOTAL_FEATURES
from neurovoice.simulator import EEGSimulator
from neurovoice.preprocessing import SignalPreprocessor
from neurovoice.features import extract_features_with_metadata, get_feature_config
from neurovoice.decoder import EEGDecoder
from neurovoice.sentence_generator import SentenceGenerator

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("neurovoice.app")

# ---------------------------------------------------------------------------
# Flask & Socket.IO Setup
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["SECRET_KEY"] = "neurovoice-research-prototype-key-2026"

socketio = SocketIO(
    app,
    cors_allowed_origins="*",
    async_mode="threading",
    logger=False,
    engineio_logger=False,
)

# ---------------------------------------------------------------------------
# Core Processing Objects (Single shared instance per backend lifecycle)
# ---------------------------------------------------------------------------
simulator    = EEGSimulator(sampling_rate=SAMPLING_RATE, batch_size=25, random_seed=42)
preprocessor = SignalPreprocessor(lowcut=1.0, highcut=40.0, fs=SAMPLING_RATE)
decoder      = EEGDecoder()
sentence_gen = SentenceGenerator()

# ---------------------------------------------------------------------------
# Authoritative Shared Application State
# ---------------------------------------------------------------------------
_state_lock = threading.Lock()
_state: Dict[str, Any] = {
    # Simulation metadata
    "running":              False,
    "paused":               False,
    "simulation_mode":      "synthetic",
    "sampling_rate":        SAMPLING_RATE,
    "channel_count":        len(CHANNELS),
    "channels":             CHANNELS,
    "selected_intent":      "WATER",
    "sample_count":         0,
    "duration":             0.0,
    "experiment_id":        simulator.experiment_id,
    "noise_scale":          1.0,
    "speed_factor":         1.0,

    # Latest DSP & ML outputs
    "raw_window":           None,
    "filtered_window":      None,
    "spectral_comparison":  None,
    "features":             None,
    "decoder_result":       None,
    "sentence_result":      None,

    # Prediction & Confirmation State Machine
    # States: 'idle' | 'awaiting_confirmation' | 'confirmed' | 'rejected' | 'speaking' | 'completed'
    "active_prediction_id": None,
    "pending_sentence":     None,
    "confirmed_sentence":   None,
    "confirmation_status":  "idle",
    "confirmation_history": [],

    # Pipeline tracing & metrics
    "processing_status":    "idle",  # 'idle' | 'running' | 'completed' | 'error'
    "processing_seq":       0,
    "pipeline_trace":       None,
    "evaluation":           None,
    "error":                None,
}


def state_snapshot() -> Dict[str, Any]:
    """Return a thread-safe, JSON-serializable snapshot of active system state."""
    with _state_lock:
        return {
            k: v for k, v in _state.items()
            if k not in ("raw_window", "filtered_window")
        }


# ---------------------------------------------------------------------------
# Signal Processing & Inference Worker (Thread-Safe & Non-Blocking)
# ---------------------------------------------------------------------------
_pipeline_lock = threading.Lock()
_pipeline_busy = threading.Event()
_pipeline_seq  = 0


def run_processing_pipeline(seq: int) -> None:
    """
    Execute the DSP and ML decoding pipeline over the most recent 2.0s signal window.
    Drops stale pipeline requests if a newer sequence was already initiated, and
    prevents duplicate concurrent execution while local LLM generation is active.
    """
    global _pipeline_seq

    with _pipeline_lock:
        if seq < _pipeline_seq or _pipeline_busy.is_set():
            return
        _pipeline_seq = seq
        _pipeline_busy.set()

    pipeline_start_t = time.perf_counter()

    try:
        # ── Stage 1: Window Acquisition ──────────────────────────────────────
        buffer = simulator.get_buffer()
        window_samples = int(2.0 * SAMPLING_RATE)  # 500 samples (2.0s)
        if buffer.shape[1] < window_samples:
            return  # Insufficient samples accumulated

        window = buffer[:, -window_samples:]
        t1 = time.perf_counter()

        with _state_lock:
            _state["processing_status"] = "running"
        socketio.emit("processing_update", {"status": "running", "seq": seq})

        # ── Stage 2: SciPy Preprocessing (1-40 Hz Butterworth) ─────────────────
        prep_result = preprocessor.process(window)
        filtered    = prep_result["filtered"]
        t2 = time.perf_counter()

        # Downsample signals by 2 for lightweight network transport (125 Hz)
        raw_transport  = window[:, ::2].tolist()
        filt_transport = filtered[:, ::2].tolist()

        with _state_lock:
            _state["raw_window"]          = raw_transport
            _state["filtered_window"]     = filt_transport
            _state["spectral_comparison"] = prep_result["spectral_comparison"]

        socketio.emit("signal_update", {
            "seq":                 seq,
            "raw":                 raw_transport,
            "filtered":            filt_transport,
            "spectral_comparison": prep_result["spectral_comparison"],
            "n_samples":           prep_result["n_samples"],
            "n_channels":          prep_result["n_channels"],
            "duration":            prep_result["duration"],
            "config":              prep_result["config"],
            "proc_time":           prep_result["proc_time"],
        })

        # ── Stage 3: Feature Extraction (64 Features) ─────────────────────────
        feat_result = extract_features_with_metadata(filtered, fs=SAMPLING_RATE)
        t3 = time.perf_counter()

        with _state_lock:
            _state["features"] = {
                "n_features":      feat_result["n_features"],
                "band_powers":     feat_result["band_powers"],
                "relative_powers": feat_result["relative_powers"],
                "heatmap":         feat_result["heatmap"],
                "statistics":      feat_result["statistics"],
                "proc_time_ms":    feat_result["proc_time_ms"],
                "status":          feat_result["status"],
            }

        socketio.emit("feature_update", {
            "seq":             seq,
            "n_features":      feat_result["n_features"],
            "band_powers":     feat_result["band_powers"],
            "relative_powers": feat_result["relative_powers"],
            "heatmap":         feat_result["heatmap"],
            "statistics":      feat_result["statistics"],
            "proc_time_ms":    feat_result["proc_time_ms"],
        })

        # ── Stage 4: Machine Learning Inference (Random Forest) ────────────────
        dec_result = decoder.predict(feat_result["features"])
        t4 = time.perf_counter()

        socketio.emit("decoder_update", {
            "seq":                  seq,
            "prediction_id":        dec_result["prediction_id"],
            "mode":                 dec_result["mode"],
            "predicted_class":      dec_result["predicted_class"],
            "scores":               dec_result["scores"],
            "confidence":           dec_result["confidence"],
            "is_uncertain":         dec_result["is_uncertain"],
            "uncertainty_reason":   dec_result["uncertainty_reason"],
            "inference_time_ms":    dec_result["inference_time_ms"],
            "status":               dec_result["status"],
        })

        # ── Stage 5: Context-Aware Sentence Generation (Local Qwen 7B) ─────────
        recent_ctx = []
        with _state_lock:
            hist = _state.get("confirmation_history", [])
            for item in hist:
                if item.get("status") == "confirmed" and item.get("sentence"):
                    recent_ctx.append(item["sentence"])
                if len(recent_ctx) >= 2:
                    break

        sent_result = sentence_gen.generate(
            predicted_class=dec_result["predicted_class"],
            prediction_id=dec_result["prediction_id"],
            confidence=dec_result.get("confidence", 1.0),
            is_uncertain=dec_result["is_uncertain"],
            uncertainty_reason=dec_result["uncertainty_reason"],
            recent_context=recent_ctx,
        )
        t5 = time.perf_counter()

        with _state_lock:
            _state["decoder_result"]      = dec_result
            _state["active_prediction_id"] = dec_result["prediction_id"]
            _state["sentence_result"]     = sent_result
            _state["pending_sentence"]    = sent_result["sentence"]
            _state["confirmation_status"] = "awaiting_confirmation"
            _state["processing_status"]   = "completed"

        socketio.emit("sentence_update", {
            "seq":                 seq,
            "prediction_id":       dec_result["prediction_id"],
            "predicted_class":     dec_result["predicted_class"],
            "sentence":            sent_result["sentence"],
            "is_uncertain":        dec_result["is_uncertain"],
            "is_fallback":         sent_result["is_fallback"],
            "allowed_to_speak":    sent_result["allowed_to_speak"],
            "confirmation_status": "awaiting_confirmation",
            "generation_source":   sent_result.get("generation_source", "local_llm"),
            "llm_latency_ms":      sent_result.get("llm_latency_ms", 0.0),
        })

        # ── Stage 6: Build End-to-End Pipeline Trace ───────────────────────────
        total_time_ms = round((time.perf_counter() - pipeline_start_t) * 1000.0, 2)
        stage5_info = sent_result['sentence']
        if sent_result.get("generation_source") == "local_llm":
            stage5_info = f"{sent_result['sentence']} (Local Qwen 7B, {sent_result.get('llm_latency_ms', 0):.0f}ms)"

        trace = {
            "prediction_id": dec_result["prediction_id"],
            "seq":           seq,
            "timestamp":     time.time(),
            "stages": [
                {"name": "Window Acquisition", "status": "done", "time_ms": round((t1 - pipeline_start_t) * 1000.0, 2), "info": "500 samples (2.0s @ 250Hz)"},
                {"name": "Butterworth Bandpass", "status": "done", "time_ms": round((t2 - t1) * 1000.0, 2), "info": "1.0 - 40.0 Hz zero-phase"},
                {"name": "Welch Feature Extraction", "status": "done", "time_ms": round((t3 - t2) * 1000.0, 2), "info": "64 features (8ch x 8 metrics)"},
                {"name": "Random Forest Decoder", "status": "done", "time_ms": round((t4 - t3) * 1000.0, 2), "info": f"{dec_result['predicted_class']} ({dec_result['confidence']*100:.1f}%)"},
                {"name": "Sentence Formulation", "status": "done", "time_ms": round((t5 - t4) * 1000.0, 2), "info": stage5_info},
                {"name": "Confirmation Gate", "status": "pending", "time_ms": 0.0, "info": "Awaiting User Approval"},
            ],
            "total_latency_ms": total_time_ms,
        }

        with _state_lock:
            _state["pipeline_trace"] = trace

        socketio.emit("pipeline_trace", trace)
        socketio.emit("processing_update", {"status": "completed", "seq": seq})

    except Exception as exc:
        logger.exception("Error executing pipeline sequence %d", seq)
        with _state_lock:
            _state["processing_status"] = "error"
            _state["error"] = str(exc)
        socketio.emit("error_update", {
            "stage":   "processing",
            "message": str(exc),
            "seq":     seq,
        })
    finally:
        _pipeline_busy.clear()


# ---------------------------------------------------------------------------
# Simulator Batch Broadcast Callback
# ---------------------------------------------------------------------------
_last_pipeline_dispatch = 0.0
_PIPELINE_INTERVAL      = 1.0  # Execute ML decoding pipeline every 1.0 second


def on_simulator_batch(batch, intent, sample_count, t_offset, metadata=None):
    """Invoked by the background EEG simulator worker on each 25-sample chunk."""
    global _last_pipeline_dispatch, _pipeline_seq

    with _state_lock:
        _state["sample_count"]    = sample_count
        _state["duration"]        = simulator.duration
        _state["selected_intent"] = intent

    sqi = simulator.compute_signal_quality()

    # Low-latency broadcast of raw batch for oscilloscope display
    socketio.emit("eeg_update", {
        "batch":          batch.tolist(),
        "channels":       CHANNELS,
        "sample_count":   sample_count,
        "duration":       round(t_offset, 3),
        "intent":         intent,
        "signal_quality": sqi,
        "metadata":       metadata or {},
        "timestamp":      time.time(),
    })

    # Trigger processing pipeline at controlled 1-second cadence only if not already busy
    now = time.time()
    if now - _last_pipeline_dispatch >= _PIPELINE_INTERVAL:
        if not _pipeline_busy.is_set():
            _last_pipeline_dispatch = now
            seq = _pipeline_seq + 1
            threading.Thread(
                target=run_processing_pipeline,
                args=(seq,),
                daemon=True,
            ).start()


simulator.set_batch_callback(on_simulator_batch)

# ---------------------------------------------------------------------------
# Initialization Logic
# ---------------------------------------------------------------------------
def init_decoder():
    logger.info("Initializing EEG classification model …")
    decoder.ensure_ready()
    eval_results = decoder.get_evaluation_results()
    with _state_lock:
        _state["evaluation"] = eval_results
    logger.info("EEG classification engine ready.")


# ---------------------------------------------------------------------------
# HTML Web View Routes (Exactly Three Primary Pages)
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("eeg.html")

@app.route("/eeg")
def eeg_page():
    return render_template("eeg.html")

@app.route("/processing")
def processing_page():
    return render_template("processing.html")

@app.route("/communicator")
def communicator_page():
    return render_template("communicator.html")


# ---------------------------------------------------------------------------
# REST API Endpoints
# ---------------------------------------------------------------------------

@app.route("/api/health")
def api_health():
    """System health check and diagnostic status."""
    snap = state_snapshot()
    sim_status = simulator.get_status()
    ollama_status = sentence_gen.check_ollama_status()
    return jsonify({
        "status":               "healthy" if not snap.get("error") else "degraded",
        "service":              "NeuroVoice BCI Backend",
        "simulation_running":   sim_status["status"] == "running",
        "sampling_rate_hz":     SAMPLING_RATE,
        "model_loaded":         decoder.model_loaded,
        "model_type":           "RandomForestClassifier",
        "llm_model":            sentence_gen.model_name,
        "llm_available":        ollama_status.get("available", False),
        "active_prediction_id": snap.get("active_prediction_id"),
        "error":                snap.get("error"),
        "timestamp":            time.time(),
    })


@app.route("/api/status")
def api_status():
    """Return full synchronized state snapshot."""
    snap = state_snapshot()
    sim_status = simulator.get_status()
    snap.update(sim_status)
    snap["model_info"] = decoder.get_model_info()
    return jsonify({"ok": True, "status": snap})


@app.route("/api/stream/eeg")
def api_stream_eeg():
    """Lightweight HTTP polling stream for live waveforms."""
    sim_status = simulator.get_status()
    buf = simulator.get_buffer()
    # Deliver the latest 250 samples (1.0 second)
    slice_data = buf[:, -250:].tolist()
    return jsonify({
        "ok":             True,
        "status":         sim_status["status"],
        "intent":         sim_status["selected_intent"],
        "sample_count":   sim_status["sample_count"],
        "duration":       sim_status["duration"],
        "channels":       CHANNELS,
        "data":           slice_data,
        "signal_quality": sim_status.get("signal_quality"),
        "timestamp":      time.time(),
    })


@app.route("/api/processing/latest")
def api_processing_latest():
    """Return latest complete DSP, ML, and pipeline trace outputs."""
    with _state_lock:
        return jsonify({
            "ok":                   True,
            "raw_window":           _state.get("raw_window"),
            "filtered_window":      _state.get("filtered_window"),
            "spectral_comparison":  _state.get("spectral_comparison"),
            "features":             _state.get("features"),
            "decoder_result":       _state.get("decoder_result"),
            "sentence_result":      _state.get("sentence_result"),
            "active_prediction_id": _state.get("active_prediction_id"),
            "confirmation_status":  _state.get("confirmation_status"),
            "processing_status":    _state.get("processing_status"),
            "pipeline_trace":       _state.get("pipeline_trace"),
            "model_comparison":     decoder.model_comparison,
            "top_features":         decoder.top_features,
        })


@app.route("/api/simulation/start", methods=["POST"])
def api_start():
    if simulator.is_running:
        return jsonify({"ok": False, "message": "Simulation is already running"}), 400
    simulator.start()
    with _state_lock:
        _state["running"] = True
        _state["paused"]  = False
        _state["error"]   = None
    socketio.emit("simulation_status", {
        "status":        "running",
        "intent":        simulator.get_intent(),
        "sampling_rate": SAMPLING_RATE,
        "noise_scale":   simulator.noise_scale,
        "speed_factor":  simulator.speed_factor,
    })
    return jsonify({"ok": True, "message": "Simulation started"})


@app.route("/api/simulation/pause", methods=["POST"])
def api_pause():
    simulator.pause()
    with _state_lock:
        _state["paused"] = True
    socketio.emit("simulation_status", {"status": "paused"})
    return jsonify({"ok": True, "message": "Simulation paused"})


@app.route("/api/simulation/resume", methods=["POST"])
def api_resume():
    simulator.resume()
    with _state_lock:
        _state["paused"] = False
    socketio.emit("simulation_status", {"status": "running"})
    return jsonify({"ok": True, "message": "Simulation resumed"})


@app.route("/api/simulation/reset", methods=["POST"])
def api_reset():
    simulator.stop()
    time.sleep(0.08)
    simulator.reset()
    with _state_lock:
        _state.update({
            "running":              False,
            "paused":               False,
            "raw_window":           None,
            "filtered_window":      None,
            "spectral_comparison":  None,
            "features":             None,
            "decoder_result":       None,
            "sentence_result":      None,
            "confirmed_sentence":   None,
            "pending_sentence":     None,
            "active_prediction_id": None,
            "confirmation_status":  "idle",
            "processing_status":    "idle",
            "pipeline_trace":       None,
            "sample_count":         0,
            "duration":             0.0,
            "experiment_id":        simulator.experiment_id,
            "error":                None,
        })
    socketio.emit("simulation_status", {"status": "reset"})
    return jsonify({"ok": True, "message": "Simulation reset completed"})


@app.route("/api/simulation/intent", methods=["POST"])
def api_set_intent():
    data = request.get_json(silent=True) or {}
    intent = str(data.get("intent", "")).upper().strip()
    if intent not in CLASSES:
        return jsonify({
            "ok": False,
            "message": f"Invalid simulated condition {intent!r}. Valid classes: {CLASSES}",
        }), 400
    simulator.set_intent(intent)
    with _state_lock:
        _state["selected_intent"] = intent
    socketio.emit("simulation_status", {
        "status": "intent_changed",
        "intent": intent,
    })
    return jsonify({"ok": True, "intent": intent})


@app.route("/api/simulation/noise", methods=["POST"])
def api_set_noise():
    """Adjust synthetic noise scaling factor (0.0 to 3.0)."""
    data = request.get_json(silent=True) or {}
    try:
        scale = float(data.get("noise_scale", 1.0))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "message": "Invalid noise_scale value"}), 400
    simulator.set_noise_scale(scale)
    with _state_lock:
        _state["noise_scale"] = simulator.noise_scale
    socketio.emit("simulation_status", {
        "status":      "noise_changed",
        "noise_scale": simulator.noise_scale,
    })
    return jsonify({"ok": True, "noise_scale": simulator.noise_scale})


@app.route("/api/simulation/speed", methods=["POST"])
def api_set_speed():
    """Adjust simulation playback speed factor (0.5x, 1.0x, 2.0x)."""
    data = request.get_json(silent=True) or {}
    try:
        factor = float(data.get("speed_factor", 1.0))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "message": "Invalid speed_factor value"}), 400
    simulator.set_speed_factor(factor)
    with _state_lock:
        _state["speed_factor"] = simulator.speed_factor
    socketio.emit("simulation_status", {
        "status":       "speed_changed",
        "speed_factor": simulator.speed_factor,
    })
    return jsonify({"ok": True, "speed_factor": simulator.speed_factor})


@app.route("/api/processing/run", methods=["POST"])
def api_run_processing():
    """Manually dispatch a processing pipeline execution on demand."""
    global _pipeline_seq
    if not simulator.is_running and simulator.sample_count < int(2.0 * SAMPLING_RATE):
        return jsonify({
            "ok": False,
            "message": "Insufficient EEG samples. Start the simulation to accumulate data.",
        }), 400
    seq = _pipeline_seq + 1
    threading.Thread(
        target=run_processing_pipeline,
        args=(seq,),
        daemon=True,
    ).start()
    return jsonify({"ok": True, "message": "Pipeline execution initiated", "seq": seq})


@app.route("/api/evaluation")
def api_evaluation():
    """Return held-out model evaluation metrics, confusion matrix, and benchmark comparisons."""
    with _state_lock:
        ev = _state.get("evaluation")
    if ev is None:
        ev = decoder.get_evaluation_results()
    return jsonify({"ok": True, "evaluation": ev})


@app.route("/api/export/evaluation")
def api_export_evaluation():
    """Export the evaluation metrics and schema as a downloadable JSON document."""
    eval_data = decoder.get_evaluation_results()
    payload = {
        "title":               "NeuroVoice Synthetic-Data Model Evaluation Report",
        "generated_timestamp": time.time(),
        "disclaimer": (
            "SYNTHETIC-DATA EVALUATION — These results reflect performance on mathematically "
            "simulated signals and do not represent real-world imagined-speech decoding."
        ),
        "sampling_rate_hz":    SAMPLING_RATE,
        "n_channels":          len(CHANNELS),
        "channels":            CHANNELS,
        "classes":             CLASSES,
        "feature_count":       TOTAL_FEATURES,
        "feature_schema":      get_feature_config(),
        "evaluation":          eval_data,
        "model_comparison":    decoder.model_comparison,
        "top_features":        decoder.top_features,
        "llm_generation": {
            "model":    sentence_gen.model_name,
            "runtime":  "Local Ollama (Windows 11)",
            "endpoint": sentence_gen.ollama_host,
            "status":   sentence_gen.check_ollama_status(),
        },
    }
    response = make_response(json.dumps(payload, indent=2))
    response.headers["Content-Type"] = "application/json"
    response.headers["Content-Disposition"] = "attachment; filename=neurovoice_evaluation_report.json"
    return response


@app.route("/api/communicator/confirm", methods=["POST"])
def api_confirm():
    """
    Confirm an awaiting prediction with prediction-ID validation to prevent race conditions.
    """
    data = request.get_json(silent=True) or {}
    req_pred_id = data.get("prediction_id")

    with _state_lock:
        active_id = _state.get("active_prediction_id")
        sentence  = _state.get("pending_sentence")
        dec_res   = _state.get("decoder_result")

        # Stale confirmation validation
        if req_pred_id and active_id and req_pred_id != active_id:
            return jsonify({
                "ok": False,
                "message": "Confirmation rejected: This prediction has already been superseded by newer neural data.",
                "active_prediction_id": active_id,
            }), 409

        if not sentence:
            return jsonify({
                "ok": False,
                "message": "No pending sentence available to confirm.",
            }), 400

        # Safety check: Prevent confirming an uncertain fallback sentence
        if dec_res and dec_res.get("is_uncertain") and not data.get("force_uncertain"):
            return jsonify({
                "ok": False,
                "message": "Cannot speak an uncertain prediction without explicit override.",
                "is_uncertain": True,
            }), 400

        _state["confirmed_sentence"]  = sentence
        _state["confirmation_status"] = "confirmed"

        # Log confirmation history
        entry = {
            "prediction_id": active_id,
            "sentence":      sentence,
            "class":         dec_res.get("predicted_class") if dec_res else "",
            "confidence":    dec_res.get("confidence") if dec_res else 0.0,
            "timestamp":     time.time(),
            "status":        "confirmed",
        }
        hist = _state.get("confirmation_history", [])
        hist.insert(0, entry)
        _state["confirmation_history"] = hist[:25]

    socketio.emit("sentence_update", {
        "prediction_id":       active_id,
        "sentence":            sentence,
        "confirmation_status": "confirmed",
    })
    return jsonify({
        "ok":            True,
        "prediction_id": active_id,
        "sentence":      sentence,
        "status":        "confirmed",
    })


@app.route("/api/communicator/reject", methods=["POST"])
def api_reject():
    """Reject and invalidate the pending prediction."""
    with _state_lock:
        active_id = _state.get("active_prediction_id")
        _state["pending_sentence"]    = None
        _state["confirmed_sentence"]  = None
        _state["confirmation_status"] = "rejected"

        if active_id:
            entry = {
                "prediction_id": active_id,
                "sentence":      "REJECTED",
                "class":         "",
                "confidence":    0.0,
                "timestamp":     time.time(),
                "status":        "rejected",
            }
            hist = _state.get("confirmation_history", [])
            hist.insert(0, entry)
            _state["confirmation_history"] = hist[:25]

    socketio.emit("sentence_update", {
        "prediction_id":       active_id,
        "sentence":            None,
        "confirmation_status": "rejected",
    })
    return jsonify({"ok": True, "prediction_id": active_id, "status": "rejected"})


# ---------------------------------------------------------------------------
# Socket.IO Event Handlers
# ---------------------------------------------------------------------------

@socketio.on("connect")
def on_connect():
    """Deliver full synchronized experiment state on client connection."""
    snap = state_snapshot()
    sim_status = simulator.get_status()
    snap.update(sim_status)

    emit("simulation_status", {
        "status":        sim_status["status"],
        "intent":        sim_status["selected_intent"],
        "sampling_rate": sim_status["sampling_rate"],
        "sample_count":  sim_status["sample_count"],
        "duration":      sim_status["duration"],
        "noise_scale":   sim_status.get("noise_scale", 1.0),
        "speed_factor":  sim_status.get("speed_factor", 1.0),
        "experiment_id": sim_status.get("experiment_id"),
    })

    with _state_lock:
        dr   = _state.get("decoder_result")
        sr   = _state.get("sentence_result")
        cs   = _state.get("confirmation_status")
        ev   = _state.get("evaluation")
        feat = _state.get("features")
        tr   = _state.get("pipeline_trace")

    if dr:
        emit("decoder_update", {
            "prediction_id":     dr.get("prediction_id"),
            "mode":              dr.get("mode"),
            "predicted_class":   dr.get("predicted_class"),
            "scores":            dr.get("scores"),
            "confidence":        dr.get("confidence"),
            "is_uncertain":      dr.get("is_uncertain"),
            "uncertainty_reason": dr.get("uncertainty_reason"),
            "inference_time_ms": dr.get("inference_time_ms"),
            "status":            dr.get("status"),
        })

    if sr:
        emit("sentence_update", {
            "prediction_id":       dr.get("prediction_id") if dr else "",
            "predicted_class":     dr.get("predicted_class") if dr else "",
            "sentence":            sr.get("sentence"),
            "is_uncertain":        sr.get("is_uncertain", False),
            "is_fallback":         sr.get("is_fallback", False),
            "allowed_to_speak":    sr.get("allowed_to_speak", True),
            "confirmation_status": cs,
        })

    if feat:
        emit("feature_update", feat)

    if tr:
        emit("pipeline_trace", tr)

    if ev:
        emit("evaluation_update", ev)


@socketio.on("disconnect")
def on_disconnect():
    logger.debug("Client disconnected from WebSocket session")


@socketio.on("request_state")
def on_request_state():
    on_connect()


# ---------------------------------------------------------------------------
# Application Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    init_decoder()

    logger.info("NeuroVoice BCI Framework ready:")
    logger.info("  [1] EEG Monitor      : http://127.0.0.1:5000/eeg")
    logger.info("  [2] Signal Processing: http://127.0.0.1:5000/processing")
    logger.info("  [3] Communicator     : http://127.0.0.1:5000/communicator")
    logger.info("  [+] Health Status    : http://127.0.0.1:5000/api/health")

    socketio.run(
        app,
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False,
        log_output=False,
        allow_unsafe_werkzeug=True,
    )
