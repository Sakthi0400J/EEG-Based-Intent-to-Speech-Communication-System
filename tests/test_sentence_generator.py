"""
tests/test_sentence_generator.py — Unit and integration tests for local Ollama sentence generator.
Covers:
- Exact model tag verification
- Mocked HTTP requests for deterministic unit testing (timeouts, offline, malformed responses)
- Semantic safety validation across all 5 classes (WATER, HELP, YES, NO, PAIN)
- Negation and intent-reversal protection
- Medical hallucination rejection (for PAIN: locations, diagnoses, severities, durations)
- Uncertainty gating and speech suppression
- Prediction caching and deduplication
- Optional live Ollama integration test (marked live_ollama)
"""

import json
import urllib.error
from unittest.mock import MagicMock, patch
import pytest

from neurovoice import CLASSES
from neurovoice.sentence_generator import (
    SentenceGenerator,
    validate_generated_sentence,
    clean_sentence_output,
    EXACT_MODEL_TAG,
    SENTENCE_TEMPLATES,
    UNCERTAIN_SENTENCE,
    FALLBACK_SENTENCE,
)


# ═══════════════════════════════════════════════════════════════════════
# 1. Model Configuration & Tag Verification
# ═══════════════════════════════════════════════════════════════════════

def test_exact_model_tag_configured():
    """Verify that the exact required model tag is configured."""
    assert EXACT_MODEL_TAG == "cieloforge/qwen2.5-coder-7b-instruct-spec:latest"
    gen = SentenceGenerator()
    assert gen.model_name == "cieloforge/qwen2.5-coder-7b-instruct-spec:latest"


# ═══════════════════════════════════════════════════════════════════════
# 2. Output Cleaning & Preambles
# ═══════════════════════════════════════════════════════════════════════

def test_clean_sentence_output():
    assert clean_sentence_output('"I would like some water, please."') == "I would like some water, please."
    assert clean_sentence_output("'Help me please.'") == "Help me please."
    assert clean_sentence_output("Sentence: Yes, I agree.") == "Yes, I agree."
    assert clean_sentence_output("Assistant: No, that is incorrect.") == "No, that is incorrect."
    assert clean_sentence_output("**I am experiencing pain.**") == "I am experiencing pain."
    assert clean_sentence_output("Line 1.\nLine 2.") == "Line 1."


# ═══════════════════════════════════════════════════════════════════════
# 3. Semantic Validation: WATER Intent
# ═══════════════════════════════════════════════════════════════════════

def test_validate_water_valid():
    valid_sentences = [
        "I would like some water, please.",
        "Could I have a glass of water?",
        "Please bring me some water.",
        "I am thirsty and need water.",
    ]
    for s in valid_sentences:
        ok, cleaned, reason = validate_generated_sentence(s, "WATER")
        assert ok is True, f"Rejected valid WATER sentence: {s} (reason: {reason})"


def test_validate_water_rejections():
    # Missing water reference
    ok, _, reason = validate_generated_sentence("I need assistance right now.", "WATER")
    assert ok is False
    assert "missing" in reason.lower()

    # Contradictory negation
    ok, _, reason = validate_generated_sentence("I do not want water.", "WATER")
    assert ok is False
    assert "negation" in reason.lower()

    # Intent collision (PAIN keywords inside WATER)
    ok, _, reason = validate_generated_sentence("Give me water because I am in pain.", "WATER")
    assert ok is False
    assert "collided" in reason.lower()


# ═══════════════════════════════════════════════════════════════════════
# 4. Semantic Validation: HELP Intent
# ═══════════════════════════════════════════════════════════════════════

def test_validate_help_valid():
    valid_sentences = [
        "Could you please help me?",
        "I need assistance, please.",
        "Please help me right now.",
        "I need someone to assist me.",
    ]
    for s in valid_sentences:
        ok, cleaned, reason = validate_generated_sentence(s, "HELP")
        assert ok is True, f"Rejected valid HELP sentence: {s} (reason: {reason})"


def test_validate_help_rejections():
    # Missing help reference
    ok, _, reason = validate_generated_sentence("I would like a drink.", "HELP")
    assert ok is False

    # Contradictory negation
    ok, _, reason = validate_generated_sentence("Do not help me.", "HELP")
    assert ok is False

    # Intent collision with WATER
    ok, _, reason = validate_generated_sentence("Please help me get water.", "HELP")
    assert ok is False


# ═══════════════════════════════════════════════════════════════════════
# 5. Semantic Validation: YES & NO Intents (Intent Reversal Protection)
# ═══════════════════════════════════════════════════════════════════════

def test_validate_yes_valid():
    valid_sentences = [
        "Yes.",
        "Yes, I agree.",
        "That is correct.",
        "Yes, certainly.",
        "Affirmative.",
    ]
    for s in valid_sentences:
        ok, cleaned, reason = validate_generated_sentence(s, "YES")
        assert ok is True, f"Rejected valid YES sentence: {s}"


def test_validate_yes_rejections():
    # YES containing negation must be firmly rejected
    invalid_yes = [
        "No.",
        "Yes, but I disagree.",
        "I do not think so.",
        "No, that is wrong.",
        "Never.",
    ]
    for s in invalid_yes:
        ok, _, reason = validate_generated_sentence(s, "YES")
        assert ok is False, f"Erroneously accepted invalid YES sentence: {s}"


def test_validate_no_valid():
    valid_sentences = [
        "No.",
        "No, I disagree.",
        "That is not correct.",
        "No, that is wrong.",
        "I do not agree.",
    ]
    for s in valid_sentences:
        ok, cleaned, reason = validate_generated_sentence(s, "NO")
        assert ok is True, f"Rejected valid NO sentence: {s}"


def test_validate_no_rejections():
    # NO containing standalone positive affirmation without negation
    invalid_no = [
        "Yes.",
        "Yes, I agree.",
        "That is correct.",
        "Affirmative.",
    ]
    for s in invalid_no:
        ok, _, reason = validate_generated_sentence(s, "NO")
        assert ok is False, f"Erroneously accepted invalid NO sentence: {s}"


# ═══════════════════════════════════════════════════════════════════════
# 6. Semantic Validation: PAIN Intent (Strict Medical Constraints)
# ═══════════════════════════════════════════════════════════════════════

def test_validate_pain_valid():
    valid_sentences = [
        "I am experiencing pain.",
        "I feel pain.",
        "I am in discomfort.",
        "It hurts.",
    ]
    for s in valid_sentences:
        ok, cleaned, reason = validate_generated_sentence(s, "PAIN")
        assert ok is True, f"Rejected valid PAIN sentence: {s} (reason: {reason})"


def test_validate_pain_medical_hallucination_rejections():
    # Prohibited anatomical locations
    locations = [
        "I have pain in my chest.",
        "My head hurts badly.",
        "I have a pain in my stomach.",
        "My leg is in pain.",
        "My back hurts.",
    ]
    for s in locations:
        ok, _, reason = validate_generated_sentence(s, "PAIN")
        assert ok is False, f"Failed to reject PAIN with invented location: {s}"
        assert "location" in reason.lower()

    # Prohibited diagnoses/causes
    diagnoses = [
        "I have pain from an infection.",
        "My arthritis is hurting.",
        "I have headache pain from surgery.",
        "I have cancer pain.",
    ]
    for s in diagnoses:
        ok, _, reason = validate_generated_sentence(s, "PAIN")
        assert ok is False, f"Failed to reject PAIN with invented diagnosis: {s}"
        assert "diagnosis" in reason.lower()

    # Prohibited severity / duration
    severities = [
        "I have excruciating pain.",
        "My pain is a 10/10 on the scale.",
        "I have been in unbearable pain for days.",
        "I have had terrible pain since yesterday.",
    ]
    for s in severities:
        ok, _, reason = validate_generated_sentence(s, "PAIN")
        assert ok is False, f"Failed to reject PAIN with invented severity: {s}"
        assert "severity" in reason.lower()


# ═══════════════════════════════════════════════════════════════════════
# 7. Mocked Model Inference & Fallback Tests
# ═══════════════════════════════════════════════════════════════════════

def test_mock_successful_generation():
    """Verify that a valid Ollama response produces 'local_llm' source output."""
    gen = SentenceGenerator(use_llm=True)
    mock_resp = {"response": "Could I please have some water?"}

    with patch("urllib.request.urlopen") as mock_urlopen:
        mock_cm = MagicMock()
        mock_cm.read.return_value = json.dumps(mock_resp).encode("utf-8")
        mock_urlopen.return_value.__enter__.return_value = mock_cm

        res = gen.generate("WATER", prediction_id="test_pred_1")
        assert res["sentence"] == "Could I please have some water?"
        assert res["generation_source"] == "local_llm"
        assert res["model_name"] == EXACT_MODEL_TAG
        assert res["allowed_to_speak"] is True
        assert res["is_fallback"] is False
        assert res["llm_latency_ms"] >= 0.0


def test_mock_offline_ollama_fallback():
    """When Ollama is unreachable, generator must fall back to deterministic template without crashing."""
    gen = SentenceGenerator(use_llm=True)

    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("Connection refused")):
        res = gen.generate("WATER", prediction_id="test_offline_1")
        assert res["sentence"] == SENTENCE_TEMPLATES["WATER"]
        assert res["generation_source"] == "fallback"
        assert res["model_name"] is None
        assert res["allowed_to_speak"] is True
        assert res["status"] == "generated"


def test_mock_timeout_fallback():
    """When Ollama request times out, generator must fall back cleanly."""
    gen = SentenceGenerator(use_llm=True)

    with patch("urllib.request.urlopen", side_effect=TimeoutError("Request timed out")):
        res = gen.generate("HELP", prediction_id="test_timeout_1")
        assert res["sentence"] == SENTENCE_TEMPLATES["HELP"]
        assert res["generation_source"] == "fallback"
        assert res["allowed_to_speak"] is True
        assert res["status"] == "generated"


def test_mock_empty_response_fallback():
    """When Ollama returns empty response, generator must fall back to template."""
    gen = SentenceGenerator(use_llm=True)
    mock_resp = {"response": "   "}

    with patch("urllib.request.urlopen") as mock_urlopen:
        mock_cm = MagicMock()
        mock_cm.read.return_value = json.dumps(mock_resp).encode("utf-8")
        mock_urlopen.return_value.__enter__.return_value = mock_cm

        res = gen.generate("YES", prediction_id="test_empty_1")
        assert res["sentence"] == SENTENCE_TEMPLATES["YES"]
        assert res["generation_source"] == "fallback"


def test_mock_semantic_rejection_fallback():
    """When Ollama returns an intent-inconsistent sentence, validator must reject and fall back."""
    gen = SentenceGenerator(use_llm=True)
    # Model mistakenly returns HELP when intent is WATER
    mock_resp = {"response": "I need help with my homework."}

    with patch("urllib.request.urlopen") as mock_urlopen:
        mock_cm = MagicMock()
        mock_cm.read.return_value = json.dumps(mock_resp).encode("utf-8")
        mock_urlopen.return_value.__enter__.return_value = mock_cm

        res = gen.generate("WATER", prediction_id="test_bad_semantic_1")
        assert res["sentence"] == SENTENCE_TEMPLATES["WATER"]
        assert res["generation_source"] == "fallback"


# ═══════════════════════════════════════════════════════════════════════
# 8. Uncertainty & Deduplication Caching
# ═══════════════════════════════════════════════════════════════════════

def test_uncertainty_gate_bypasses_llm():
    """Uncertain predictions must never invoke Ollama and must disallow speech."""
    gen = SentenceGenerator(use_llm=True)

    with patch("urllib.request.urlopen") as mock_urlopen:
        res = gen.generate("WATER", prediction_id="pred_unc_1", is_uncertain=True, uncertainty_reason="Score 0.32")
        mock_urlopen.assert_not_called()
        assert res["is_uncertain"] is True
        assert res["allowed_to_speak"] is False
        assert res["generation_source"] == "uncertainty_gate"
        assert res["sentence"] == UNCERTAIN_SENTENCE


def test_deduplication_caching():
    """Duplicate calls with the same prediction_id must return cached result without extra HTTP calls."""
    gen = SentenceGenerator(use_llm=True)
    mock_resp = {"response": "Could I have some water?"}

    with patch("urllib.request.urlopen") as mock_urlopen:
        mock_cm = MagicMock()
        mock_cm.read.return_value = json.dumps(mock_resp).encode("utf-8")
        mock_urlopen.return_value.__enter__.return_value = mock_cm

        r1 = gen.generate("WATER", prediction_id="cache_pred_123")
        r2 = gen.generate("WATER", prediction_id="cache_pred_123")

        assert r1["sentence"] == r2["sentence"]
        # urlopen called only once due to deduplication cache!
        assert mock_urlopen.call_count == 1


# ═══════════════════════════════════════════════════════════════════════
# 9. Real Local Ollama Integration Test (Live Environment)
# ═══════════════════════════════════════════════════════════════════════

def test_live_ollama_integration():
    """
    Integration test executing a real inference call to the local Ollama instance
    with the exact model tag 'cieloforge/qwen2.5-coder-7b-instruct-spec:latest'.
    """
    gen = SentenceGenerator(use_llm=True, timeout=12.0)
    status = gen.check_ollama_status(force=True)

    if not status.get("available"):
        pytest.skip(f"Local Ollama or model not available: {status.get('error')}")

    res = gen.generate(
        "WATER",
        prediction_id="live_test_001",
        confidence=0.96,
        recent_context=["I need help."],
    )

    assert res["is_valid_class"] is True
    assert res["is_uncertain"] is False
    assert res["allowed_to_speak"] is True
    assert "water" in res["sentence"].lower()
    assert res["generation_source"] in ("local_llm", "fallback")
    if res["generation_source"] == "local_llm":
        assert res["model_name"] == EXACT_MODEL_TAG
        assert res["llm_latency_ms"] > 0.0
