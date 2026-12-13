"""
sentence_generator.py — Local AI-Powered & Context-Aware Sentence Generator for NeuroVoice.

Transforms decoded BCI communication intents (WATER, HELP, YES, NO, PAIN) into natural,
spoken English sentences using a verified local Ollama LLM:
    Model Tag: cieloforge/qwen2.5-coder-7b-instruct-spec:latest
    Endpoint:  http://localhost:11434/api/generate

Safety & Clinical Architecture:
1. Ground Truth Separation: Receives only the classifier's predicted intent, never ground-truth labels.
2. Semantic Validation: Strictly validates output to prevent intent reversal, intent switching,
   or medical hallucination (for PAIN: no invented anatomical locations, diagnoses, or severities).
3. Uncertainty Gate: Low-confidence predictions (< threshold) immediately emit a cautious prompt
   and disallow speech ("allowed_to_speak = False") without invoking the LLM.
4. Deterministic Safe Fallback: If Ollama is offline, times out, or produces invalid output,
   the generator seamlessly falls back to canonical deterministic templates.
5. Deduplication & Provenance: Caches by prediction_id to prevent redundant inference, and
   records latency, generation source ('local_llm' vs 'fallback'), and validation metadata.
"""

import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from neurovoice import CLASSES

logger = logging.getLogger("neurovoice.sentence_generator")

# ---------------------------------------------------------------------------
# Model & Endpoint Configuration (Exact Local Ollama Model)
# ---------------------------------------------------------------------------
EXACT_MODEL_TAG: str = "cieloforge/qwen2.5-coder-7b-instruct-spec:latest"
DEFAULT_OLLAMA_HOST: str = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_TIMEOUT: float = float(os.environ.get("NEUROVOICE_LLM_TIMEOUT", "6.0"))
DEFAULT_TEMPERATURE: float = 0.2

# Canonical deterministic fallback templates
SENTENCE_TEMPLATES: Dict[str, str] = {
    "WATER": "I would like some water, please.",
    "HELP":  "Could you please help me?",
    "YES":   "Yes.",
    "NO":    "No.",
    "PAIN":  "I am experiencing pain.",
}

# Standard safety fallbacks
FALLBACK_SENTENCE: str  = "Please confirm the intended message."
UNCERTAIN_SENTENCE: str = "Prediction uncertain — please confirm or retry."

# Prohibited medical details for PAIN intent (clinical safety rule)
PROHIBITED_PAIN_LOCATIONS = {
    "head", "chest", "stomach", "back", "leg", "arm", "neck", "throat",
    "eye", "ear", "hand", "foot", "belly", "abdomen", "body", "knee",
    "shoulder", "tooth", "teeth", "muscle", "joint", "spine", "hip",
}
PROHIBITED_PAIN_DIAGNOSES = {
    "injury", "disease", "illness", "infection", "surgery", "cancer",
    "headache", "migraine", "stroke", "seizure", "fracture", "cut",
    "wound", "burn", "trauma", "arthritis", "cramp",
}
PROHIBITED_PAIN_SEVERITY = {
    "excruciating", "unbearable", "agony", "terrible", "severe", "mild",
    "hours", "days", "yesterday", "since", "all day", "scale", "10/10",
    "killing me", "worst", "uncontrollable",
}


# ---------------------------------------------------------------------------
# Semantic Output Validation Layer
# ---------------------------------------------------------------------------
def clean_sentence_output(raw_text: str) -> str:
    """Strip quotes, markdown, and conversational preambles from model output."""
    if not raw_text:
        return ""
    text = raw_text.strip()
    # If multiple lines, take the first non-empty line
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        text = lines[0]

    # Remove conversational prefixes like "Sentence:", "Assistant:", etc.
    text = re.sub(r'^(sentence|spoken sentence|response|assistant|ai|output|user):\s*', '', text, flags=re.IGNORECASE)
    # Strip surrounding quotes and markdown formatting
    text = text.strip('"\'`*#_')
    text = text.strip()
    return text


def validate_generated_sentence(sentence: str, target_intent: str) -> Tuple[bool, str, Optional[str]]:
    """
    Validate that the generated sentence strictly expresses the target intent
    without contradictions, intent reversals, or medical hallucinations.

    Returns
    -------
    (is_valid: bool, cleaned_sentence: str, rejection_reason: Optional[str])
    """
    cleaned = clean_sentence_output(sentence)
    if not cleaned:
        return False, "", "Empty sentence output"

    # Length & structure checks
    if len(cleaned) < 2:
        return False, cleaned, "Sentence too short"
    if len(cleaned) > 140:
        return False, cleaned, f"Sentence exceeds max length (140 chars): {len(cleaned)}"

    words = re.findall(r"\b[\w']+\b", cleaned.lower())
    if len(words) < 1:
        return False, cleaned, "No words found"
    if len(words) > 25:
        return False, cleaned, f"Sentence exceeds max word count (25 words): {len(words)}"

    # Multiple sentences check (more than one sentence-terminating punctuation followed by capital letter)
    sentences = [s.strip() for s in re.split(r'[.!?]+', cleaned) if s.strip()]
    if len(sentences) > 2:
        return False, cleaned, "Contains multiple independent sentences"

    lower = cleaned.lower()
    word_set = set(words)

    # Reject common conversational noise / prompt leakage
    forbidden_meta = {"sure", "here is", "as an ai", "i cannot", "instruction", "intent"}
    for meta in forbidden_meta:
        if meta in lower:
            return False, cleaned, f"Contains conversational meta-phrase: '{meta}'"

    # ── Intent-Specific Semantic Checks ────────────────────────────────────
    intent = target_intent.upper()

    if intent == "WATER":
        has_water = bool(re.search(r"\b(water|drink|thirst|thirsty|glass of water)\b", lower))
        if not has_water:
            return False, cleaned, "WATER intent missing water/drink reference"
        # Reject contradictory negation
        if re.search(r"\b(no water|not water|don't want water|do not want water|without water)\b", lower):
            return False, cleaned, "WATER intent contains contradictory negation"
        # Reject intent collision
        if any(w in word_set for w in ("pain", "hurt", "hurting")):
            return False, cleaned, "WATER intent collided with PAIN keywords"

    elif intent == "HELP":
        has_help = bool(re.search(r"\b(help|assist|assistance|need someone)\b", lower))
        if not has_help:
            return False, cleaned, "HELP intent missing help/assistance reference"
        if re.search(r"\b(no help|don't help|do not help|not need help|no assistance)\b", lower):
            return False, cleaned, "HELP intent contains contradictory negation"
        if any(w in word_set for w in ("water", "thirst", "pain", "hurt")):
            return False, cleaned, "HELP intent collided with other intent keywords"

    elif intent == "YES":
        affirmative = {"yes", "yeah", "yep", "agree", "correct", "affirmative", "right", "sure", "indeed", "certainly"}
        has_affirmation = any(w in word_set for w in affirmative)
        if not has_affirmation:
            return False, cleaned, "YES intent missing affirmative token"
        # Absolute rejection of negation in YES intent
        negation = {"no", "not", "disagree", "never", "nope", "wrong", "neither", "deny"}
        if any(w in word_set for w in negation):
            return False, cleaned, "YES intent contains negation — intent reversal prohibited"
        if any(w in word_set for w in ("water", "help", "pain", "hurt")):
            return False, cleaned, "YES intent collided with action intent keywords"

    elif intent == "NO":
        negation = {"no", "disagree", "not", "incorrect", "wrong", "nope", "never"}
        has_negation = any(w in word_set for w in negation)
        if not has_negation:
            return False, cleaned, "NO intent missing negative token"
        # Reject isolated positive affirmation without negative context
        if "yes" in word_set or "yep" in word_set or "affirmative" in word_set:
            return False, cleaned, "NO intent contains affirmative token — intent confusion"
        if any(w in word_set for w in ("water", "help", "pain", "hurt")):
            return False, cleaned, "NO intent collided with action intent keywords"

    elif intent == "PAIN":
        has_pain = bool(re.search(r"\b(pain|hurt|hurts|hurting|ache|aching|discomfort|sore)\b", lower))
        if not has_pain:
            return False, cleaned, "PAIN intent missing pain/ache reference"
        if re.search(r"\b(no pain|not in pain|don't feel pain|do not feel pain|pain-free)\b", lower):
            return False, cleaned, "PAIN intent contains contradictory negation"

        # Strict Clinical Medical Constraints: NO invented locations, causes, or severities
        found_locations = word_set.intersection(PROHIBITED_PAIN_LOCATIONS)
        if found_locations:
            return False, cleaned, f"PAIN intent invented body location: {found_locations}"

        found_diagnoses = word_set.intersection(PROHIBITED_PAIN_DIAGNOSES)
        if found_diagnoses:
            return False, cleaned, f"PAIN intent invented medical diagnosis/cause: {found_diagnoses}"

        found_severity = word_set.intersection(PROHIBITED_PAIN_SEVERITY)
        if found_severity:
            return False, cleaned, f"PAIN intent invented medical severity/duration: {found_severity}"

        if any(w in word_set for w in ("water", "thirst")):
            return False, cleaned, "PAIN intent collided with WATER intent"

    else:
        return False, cleaned, f"Unrecognized intent: {target_intent}"

    # Ensure sentence ends with appropriate punctuation
    if cleaned and cleaned[-1] not in ".!?":
        cleaned += "."

    return True, cleaned, None


# ---------------------------------------------------------------------------
# SentenceGenerator Implementation
# ---------------------------------------------------------------------------
class SentenceGenerator:
    """
    Context-aware sentence generator connecting to local Ollama (Qwen 2.5 7B)
    with strict semantic safety validation and deterministic fallbacks.
    """

    def __init__(
        self,
        templates: Optional[Dict[str, str]] = None,
        fallback: str = FALLBACK_SENTENCE,
        uncertain_fallback: str = UNCERTAIN_SENTENCE,
        ollama_host: str = DEFAULT_OLLAMA_HOST,
        model_name: str = EXACT_MODEL_TAG,
        timeout: float = DEFAULT_TIMEOUT,
        temperature: float = DEFAULT_TEMPERATURE,
        use_llm: bool = True,
    ) -> None:
        self.templates = templates if templates is not None else SENTENCE_TEMPLATES.copy()
        self.fallback  = fallback
        self.uncertain_fallback = uncertain_fallback
        self.ollama_host = ollama_host.rstrip("/")
        self.model_name = model_name
        self.timeout = timeout
        self.temperature = temperature
        self.use_llm = use_llm

        self._lock = threading.Lock()
        self._cache: Dict[str, Dict[str, Any]] = {}  # prediction_id -> result
        self._last_ollama_check: Optional[float] = None
        self._ollama_available: bool = False

    # ------------------------------------------------------------------
    # Ollama Connectivity & Status Inspection
    # ------------------------------------------------------------------
    def check_ollama_status(self, force: bool = False) -> Dict[str, Any]:
        """Verify that local Ollama is running and has the exact required model."""
        now = time.time()
        if not force and self._last_ollama_check and (now - self._last_ollama_check < 30.0):
            return {
                "available": self._ollama_available,
                "endpoint": f"{self.ollama_host}/api/generate",
                "model": self.model_name,
            }

        url = f"{self.ollama_host}/api/tags"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "NeuroVoice/2.0"})
            with urllib.request.urlopen(req, timeout=2.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = [m.get("name") for m in data.get("models", [])]
                has_exact_model = any(self.model_name in m for m in models)

                with self._lock:
                    self._ollama_available = has_exact_model
                    self._last_ollama_check = now

                return {
                    "available": has_exact_model,
                    "endpoint": f"{self.ollama_host}/api/generate",
                    "model": self.model_name,
                    "models_found": models,
                    "error": None if has_exact_model else f"Model '{self.model_name}' not in local Ollama list",
                }
        except Exception as exc:
            with self._lock:
                self._ollama_available = False
                self._last_ollama_check = now
            return {
                "available": False,
                "endpoint": f"{self.ollama_host}/api/generate",
                "model": self.model_name,
                "error": str(exc),
            }

    # ------------------------------------------------------------------
    # Prompt Construction
    # ------------------------------------------------------------------
    def _build_prompt(self, intent: str, recent_context: Optional[List[str]] = None) -> str:
        """Construct a constrained prompt enforcing single-sentence semantic fidelity."""
        context_block = ""
        if recent_context and len(recent_context) > 0:
            cleaned_ctx = " | ".join(recent_context[:2])
            context_block = (
                f"Conversational Context (prior confirmed messages): '{cleaned_ctx}'\n"
                f"Note: Use prior context ONLY for natural conversational continuity. "
                f"You must NEVER override, contradict, or substitute the CURRENT intent.\n"
            )

        prompt = (
            "You are an assistive speech generator for an individual with severe speech impairment.\n"
            "Express the user's verified communication intent as exactly ONE short, natural, polite spoken English sentence suitable for text-to-speech.\n\n"
            "Intent Rules:\n"
            "- WATER: request water (e.g. 'Could I have some water, please?', 'I would like some water.')\n"
            "- HELP: request help or assistance (e.g. 'Could you please help me?', 'I need some assistance.')\n"
            "- YES: affirmative agreement (e.g. 'Yes.', 'Yes, I agree.', 'That is correct.')\n"
            "- NO: negative disagreement (e.g. 'No.', 'No, that is not correct.', 'I disagree.')\n"
            "- PAIN: state the feeling of pain (e.g. 'I am in pain.', 'I am feeling pain.'). "
            "CRITICAL MEDICAL RULE: NEVER mention body parts (head, back, chest, etc.), causes, injuries, or pain scale/duration.\n\n"
            f"{context_block}"
            f"Current Intent: {intent}\n"
            "Strict Constraints: Output ONLY the single spoken sentence. Do not include quotes, markdown, or explanations.\n"
            "Spoken Sentence:"
        )
        return prompt

    # ------------------------------------------------------------------
    # Local Inference Execution
    # ------------------------------------------------------------------
    def _query_ollama(self, prompt: str, temperature: float) -> Tuple[Optional[str], float, Optional[str]]:
        """
        Execute an HTTP POST request to the local Ollama /api/generate endpoint.
        Returns (raw_text, latency_seconds, error_message).
        """
        url = f"{self.ollama_host}/api/generate"
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": 30,
                "stop": ["\n", "User:", "System:", "Context:", "Intent:", "Instruction:"],
            },
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", "User-Agent": "NeuroVoice/2.0"},
        )

        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw_data = resp.read().decode("utf-8")
                res = json.loads(raw_data)
                dt = time.perf_counter() - t0
                return res.get("response", "").strip(), dt, None
        except urllib.error.URLError as err:
            dt = time.perf_counter() - t0
            return None, dt, f"Ollama connection error: {err.reason}"
        except TimeoutError:
            dt = time.perf_counter() - t0
            return None, dt, f"Ollama request timed out after {self.timeout}s"
        except Exception as exc:
            dt = time.perf_counter() - t0
            return None, dt, f"Ollama request error: {str(exc)}"

    # ------------------------------------------------------------------
    # Public Generation Interface
    # ------------------------------------------------------------------
    def generate(
        self,
        predicted_class: str,
        prediction_id: Optional[str] = None,
        confidence: float = 1.0,
        is_uncertain: bool = False,
        uncertainty_reason: Optional[str] = None,
        recent_context: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Generate a confirmed communication sentence with provenance metadata.
        Primary path: Local Ollama Qwen 2.5 7B Instruct.
        Fallback path: Deterministic templates.
        """
        t_start = time.perf_counter()
        intent = predicted_class.strip().upper() if predicted_class else ""
        is_valid = intent in self.templates

        # Deduplication check: return cached prediction immediately if available
        if prediction_id:
            with self._lock:
                if prediction_id in self._cache:
                    return self._cache[prediction_id]

        # ── 1. Uncertainty Gate ──────────────────────────────────────────────
        if is_uncertain:
            total_dt = (time.perf_counter() - t_start) * 1000.0
            res = {
                "sentence":           self.uncertain_fallback,
                "source_class":       intent,
                "prediction_id":      prediction_id,
                "is_valid_class":     is_valid,
                "is_uncertain":       True,
                "uncertainty_reason": uncertainty_reason or "Confidence below threshold",
                "is_fallback":        True,
                "status":             "uncertain",
                "allowed_to_speak":   False,
                "generation_source":  "uncertainty_gate",
                "model_name":         None,
                "llm_latency_ms":     0.0,
                "validation_latency_ms": 0.0,
                "total_latency_ms":   round(total_dt, 2),
            }
            if prediction_id:
                with self._lock:
                    self._cache[prediction_id] = res
            return res

        # ── 2. Invalid Class Fallback ────────────────────────────────────────
        if not is_valid:
            total_dt = (time.perf_counter() - t_start) * 1000.0
            res = {
                "sentence":           self.fallback,
                "source_class":       intent,
                "prediction_id":      prediction_id,
                "is_valid_class":     False,
                "is_uncertain":       False,
                "uncertainty_reason": None,
                "is_fallback":        True,
                "status":             "fallback",
                "allowed_to_speak":   False,
                "generation_source":  "fallback",
                "model_name":         None,
                "llm_latency_ms":     0.0,
                "validation_latency_ms": 0.0,
                "total_latency_ms":   round(total_dt, 2),
            }
            if prediction_id:
                with self._lock:
                    self._cache[prediction_id] = res
            return res

        # ── 3. Primary Path: Local Ollama LLM Generation ─────────────────────
        if self.use_llm:
            prompt = self._build_prompt(intent, recent_context)
            raw_text, llm_dt, err_msg = self._query_ollama(prompt, self.temperature)

            if raw_text:
                t_val0 = time.perf_counter()
                is_valid_sem, cleaned_sent, rej_reason = validate_generated_sentence(raw_text, intent)
                val_dt = time.perf_counter() - t_val0

                # If first attempt failed validation, try one fast zero-temperature retry
                if not is_valid_sem:
                    logger.warning(
                        "LLM output rejected for intent %s: '%s' (Reason: %s). Attempting bounded retry.",
                        intent, raw_text, rej_reason
                    )
                    strict_prompt = (
                        f"Express the communication intent {intent} in one short polite sentence.\n"
                        f"Intent: {intent}\nSentence:"
                    )
                    raw_retry, retry_dt, retry_err = self._query_ollama(strict_prompt, temperature=0.0)
                    llm_dt += retry_dt
                    if raw_retry:
                        t_val1 = time.perf_counter()
                        is_valid_sem, cleaned_sent, rej_reason = validate_generated_sentence(raw_retry, intent)
                        val_dt += (time.perf_counter() - t_val1)

                if is_valid_sem:
                    total_dt = (time.perf_counter() - t_start) * 1000.0
                    res = {
                        "sentence":           cleaned_sent,
                        "source_class":       intent,
                        "prediction_id":      prediction_id,
                        "is_valid_class":     True,
                        "is_uncertain":       False,
                        "uncertainty_reason": None,
                        "is_fallback":        False,
                        "status":             "generated",
                        "allowed_to_speak":   True,
                        "generation_source":  "local_llm",
                        "model_name":         self.model_name,
                        "llm_latency_ms":     round(llm_dt * 1000.0, 2),
                        "validation_latency_ms": round(val_dt * 1000.0, 2),
                        "total_latency_ms":   round(total_dt, 2),
                    }
                    if prediction_id:
                        with self._lock:
                            self._cache[prediction_id] = res
                    return res
                else:
                    logger.warning(
                        "LLM generation failed validation after retry (%s). Reverting to deterministic fallback.",
                        rej_reason
                    )
            else:
                logger.info(
                    "Local Ollama generation unavailable (%s). Using deterministic template fallback.",
                    err_msg or "Empty response"
                )

        # ── 4. Deterministic Safe Fallback Path ──────────────────────────────
        total_dt = (time.perf_counter() - t_start) * 1000.0
        fallback_sentence = self.templates.get(intent, self.fallback)
        res = {
            "sentence":           fallback_sentence,
            "source_class":       intent,
            "prediction_id":      prediction_id,
            "is_valid_class":     True,
            "is_uncertain":       False,
            "uncertainty_reason": None,
            "is_fallback":        True if not self.use_llm else False,
            "status":             "generated",
            "allowed_to_speak":   True,
            "generation_source":  "fallback",
            "model_name":         None,
            "llm_latency_ms":     0.0,
            "validation_latency_ms": 0.0,
            "total_latency_ms":   round(total_dt, 2),
        }
        if prediction_id:
            with self._lock:
                self._cache[prediction_id] = res
        return res

    def get_all_templates(self) -> Dict[str, str]:
        """Return a copy of the active fallback sentence templates."""
        return self.templates.copy()

    def list_classes(self) -> List[str]:
        """Return the list of recognized class labels."""
        return list(self.templates.keys())
