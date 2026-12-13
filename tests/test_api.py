"""tests/test_api.py — Integration tests for Flask routes and state machine."""
import json
import time
import pytest
from app import app, simulator, decoder, _state, _state_lock


@pytest.fixture
def client():
    app.config["TESTING"] = True
    decoder.ensure_ready()
    with app.test_client() as c:
        yield c


# ── Page Routes ─────────────────────────────────────────────────────────

def test_page_routes_render(client):
    for endpoint in ("/", "/eeg", "/processing", "/communicator"):
        resp = client.get(endpoint)
        assert resp.status_code in (200, 302), f"Failed for {endpoint}"
        if resp.status_code == 200:
            assert b"NeuroVoice" in resp.data or b"neurovoice" in resp.data.lower()


# ── Health & Diagnostics ────────────────────────────────────────────────

def test_api_health(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] in ("healthy", "degraded")
    assert "simulation_running" in data
    assert "model_loaded" in data
    assert "sampling_rate_hz" in data


def test_api_export_evaluation(client):
    resp = client.get("/api/export/evaluation")
    assert resp.status_code == 200
    data = resp.get_json()
    assert "evaluation" in data
    assert "model_comparison" in data
    assert "top_features" in data
    assert "disclaimer" in data


# ── Simulation Controls ─────────────────────────────────────────────────

def test_simulation_start_and_double_start(client):
    # Reset to clean state first
    client.post("/api/simulation/reset")

    # Start
    r_start = client.post("/api/simulation/start")
    assert r_start.status_code == 200
    assert r_start.get_json()["ok"] is True

    # Redundant start returns 400
    r_double = client.post("/api/simulation/start")
    assert r_double.status_code == 400

    # Cleanup: reset
    client.post("/api/simulation/reset")


def test_simulation_pause_resume(client):
    client.post("/api/simulation/reset")
    client.post("/api/simulation/start")

    r_pause = client.post("/api/simulation/pause")
    assert r_pause.status_code == 200
    assert r_pause.get_json()["ok"] is True

    r_res = client.post("/api/simulation/resume")
    assert r_res.status_code == 200
    assert r_res.get_json()["ok"] is True

    client.post("/api/simulation/reset")


def test_simulation_reset(client):
    r_reset = client.post("/api/simulation/reset")
    assert r_reset.status_code == 200
    assert r_reset.get_json()["ok"] is True


def test_set_intent(client):
    resp = client.post("/api/simulation/intent",
                       data=json.dumps({"intent": "HELP"}),
                       content_type="application/json")
    assert resp.status_code == 200

    # Invalid intent
    r_err = client.post("/api/simulation/intent",
                        data=json.dumps({"intent": "FLY"}),
                        content_type="application/json")
    assert r_err.status_code == 400


def test_set_noise_scale(client):
    resp = client.post("/api/simulation/noise",
                       data=json.dumps({"noise_scale": 1.5}),
                       content_type="application/json")
    assert resp.status_code == 200


def test_set_speed_factor(client):
    resp = client.post("/api/simulation/speed",
                       data=json.dumps({"speed_factor": 2.0}),
                       content_type="application/json")
    assert resp.status_code == 200


# ── Confirmation State Machine ──────────────────────────────────────────

def test_confirmation_stale_rejection(client):
    """Confirming or rejecting with a mismatched prediction_id should return 409."""
    # Seed a pending prediction in state
    with _state_lock:
        _state["active_prediction_id"] = "pred_real_123"
        _state["pending_sentence"] = "I need water, please."
        _state["decoder_result"] = {"predicted_class": "WATER", "confidence": 0.95, "is_uncertain": False}
        _state["confirmation_status"] = "pending"

    r_stale_conf = client.post("/api/communicator/confirm",
                               data=json.dumps({"prediction_id": "stale_999"}),
                               content_type="application/json")
    assert r_stale_conf.status_code == 409

    # Correct prediction_id should succeed
    r_ok = client.post("/api/communicator/confirm",
                       data=json.dumps({"prediction_id": "pred_real_123"}),
                       content_type="application/json")
    assert r_ok.status_code == 200
    assert r_ok.get_json()["status"] == "confirmed"


def test_reject_route(client):
    with _state_lock:
        _state["active_prediction_id"] = "pred_rej_1"
        _state["pending_sentence"] = "Help me."
        _state["decoder_result"] = {"predicted_class": "HELP", "confidence": 0.9, "is_uncertain": False}
        _state["confirmation_status"] = "pending"

    r = client.post("/api/communicator/reject",
                    data=json.dumps({}),
                    content_type="application/json")
    assert r.status_code == 200
    assert r.get_json()["status"] == "rejected"


# ── Streaming / Polling Fallbacks ───────────────────────────────────────

def test_polling_eeg_stream(client):
    r_stream = client.get("/api/stream/eeg")
    assert r_stream.status_code == 200
    d = r_stream.get_json()
    assert "channels" in d
    assert "signal_quality" in d


def test_polling_processing_latest(client):
    r_proc = client.get("/api/processing/latest")
    assert r_proc.status_code == 200
    d = r_proc.get_json()
    assert "ok" in d
    assert d["ok"] is True
