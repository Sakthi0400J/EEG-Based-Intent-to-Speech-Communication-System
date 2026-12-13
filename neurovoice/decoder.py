"""
decoder.py — Synthetic EEG classifier for NeuroVoice.

Trains a Random Forest classifier on synthetically generated EEG features,
evaluates it against an independent baseline (Logistic Regression) on held-out
synthetic test trials, saves the model with Joblib, and provides real-time
inference with confidence estimation and prediction tracking.

IMPORTANT: The classifier learns relationships deliberately encoded in the
synthetic signal generator. It does not demonstrate that real EEG signals
contain enough information to decode imagined speech.
"""

import json
import logging
import time
import uuid
from pathlib import Path
from typing import Optional, Dict, Any, List

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import make_pipeline

from neurovoice import CLASSES, TOTAL_FEATURES, SAMPLING_RATE
from neurovoice.simulator import EEGSimulator
from neurovoice.preprocessing import SignalPreprocessor
from neurovoice.features import extract_features, get_feature_config
from neurovoice.evaluation import evaluate_classifier

logger = logging.getLogger(__name__)

MODEL_DIR   = Path(__file__).parent.parent / "models"
MODEL_PATH  = MODEL_DIR / "synthetic_eeg_model.joblib"
CONFIG_PATH = MODEL_DIR / "model_config.json"

DEFAULT_N_ESTIMATORS = 150
DEFAULT_RANDOM_STATE = 42
DEFAULT_CONFIDENCE_THRESHOLD = 0.40  # Under 5-class random chance (0.20), 0.40 is conservative


class EEGDecoder:
    """
    Trains, validates, persists, and executes the synthetic EEG classification engine.

    Parameters
    ----------
    model_path : Path
        Filesystem location of the joblib model artifact.
    config_path : Path
        Filesystem location of the model metadata JSON file.
    random_state : int
        Seed for deterministic training and reproducible evaluation.
    confidence_threshold : float
        Minimum top-class score required to accept a prediction without an uncertainty flag.
    """

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        config_path: Path = CONFIG_PATH,
        random_state: int = DEFAULT_RANDOM_STATE,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.model_path   = Path(model_path)
        self.config_path  = Path(config_path)
        self.random_state = random_state
        self.confidence_threshold = confidence_threshold

        self.model: Optional[RandomForestClassifier] = None
        self.label_encoder = LabelEncoder().fit(CLASSES)
        self.evaluation_results: Optional[Dict[str, Any]] = None
        self.model_comparison: Optional[Dict[str, Any]] = None
        self.top_features: Optional[List[Dict[str, Any]]] = None
        self.model_loaded: bool = False
        self.n_train: int = 0
        self.n_test:  int = 0

    # ------------------------------------------------------------------
    # Training & Benchmark Pipeline
    # ------------------------------------------------------------------

    def train(
        self,
        n_trials_per_class: int = 40,
        trial_duration: float = 2.0,
        n_estimators: int = DEFAULT_N_ESTIMATORS,
    ) -> Dict[str, Any]:
        """
        Generate independent synthetic trial datasets, extract canonical features,
        train Random Forest alongside a Logistic Regression benchmark, and evaluate.
        """
        logger.info("Generating synthetic EEG dataset (seed=%d) …", self.random_state)
        sim = EEGSimulator(random_seed=self.random_state)
        preprocessor = SignalPreprocessor()

        # Generate independent trials (no window overlap leakage)
        X_raw_train, y_train, X_raw_test, y_test = sim.generate_dataset(
            n_trials_per_class=n_trials_per_class,
            trial_duration=trial_duration,
            random_seed=self.random_state,
        )

        logger.info("Extracting features: %d train, %d test trials …", len(y_train), len(y_test))
        X_train = self._extract_feature_matrix(X_raw_train, preprocessor)
        X_test  = self._extract_feature_matrix(X_raw_test,  preprocessor)

        self.n_train = len(y_train)
        self.n_test  = len(y_test)

        # ── 1. Train Primary Baseline: Random Forest ────────────────────────
        logger.info("Training primary Random Forest (%d trees) …", n_estimators)
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.model.fit(X_train, y_train)

        # Evaluate primary model on held-out test set
        y_pred_rf = self.model.predict(X_test)
        self.evaluation_results = evaluate_classifier(y_test, y_pred_rf, CLASSES)
        self.evaluation_results["n_train"] = self.n_train
        self.evaluation_results["n_test"]  = self.n_test
        self.evaluation_results["model_type"] = "RandomForestClassifier"

        # ── 2. Train Benchmark Alternative: Logistic Regression (Standardized)
        logger.info("Training benchmark Logistic Regression for comparison …")
        lr_pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=self.random_state)
        )
        lr_pipe.fit(X_train, y_train)
        y_pred_lr = lr_pipe.predict(X_test)
        eval_lr = evaluate_classifier(y_test, y_pred_lr, CLASSES)

        self.model_comparison = {
            "primary": {
                "name": f"Random Forest ({n_estimators} trees)",
                "accuracy": self.evaluation_results["accuracy"],
                "balanced_accuracy": self.evaluation_results["balanced_accuracy"],
                "f1_macro": self.evaluation_results["f1_macro"],
            },
            "benchmark": {
                "name": "Standardized Logistic Regression",
                "accuracy": eval_lr["accuracy"],
                "balanced_accuracy": eval_lr["balanced_accuracy"],
                "f1_macro": eval_lr["f1_macro"],
            },
            "comparison_notes": (
                "Both models were trained on the identical 64-feature synthetic training set "
                "and evaluated on the identical held-out test trials."
            ),
        }
        self.evaluation_results["model_comparison"] = self.model_comparison

        # ── 3. Feature Importance Extraction ───────────────────────────────
        feature_cfg = get_feature_config()
        feature_names = [item["name"] for item in feature_cfg["schema"]]
        importances = self.model.feature_importances_
        sorted_indices = np.argsort(importances)[::-1]

        self.top_features = [
            {
                "rank": i + 1,
                "index": int(idx),
                "name": feature_names[idx],
                "importance": round(float(importances[idx]), 4),
            }
            for i, idx in enumerate(sorted_indices[:10])
        ]
        self.evaluation_results["top_features"] = self.top_features

        logger.info(
            "Evaluation complete — Random Forest Acc: %.3f, Logistic Regression Acc: %.3f",
            self.evaluation_results["accuracy"],
            eval_lr["accuracy"],
        )

        self._save(n_estimators)
        self.model_loaded = True

        return {
            "status":           "trained",
            "n_train":          self.n_train,
            "n_test":           self.n_test,
            "n_features":       TOTAL_FEATURES,
            "evaluation":       self.evaluation_results,
            "model_comparison": self.model_comparison,
            "top_features":     self.top_features,
        }

    def _extract_feature_matrix(
        self,
        X_raw: np.ndarray,
        preprocessor: SignalPreprocessor,
    ) -> np.ndarray:
        """Process trials and extract canonical 64-element vectors."""
        features_list = []
        for trial in X_raw:
            result = preprocessor.process(trial)
            fvec   = extract_features(result["filtered"], fs=preprocessor.fs)
            features_list.append(fvec)
        return np.array(features_list, dtype=np.float64)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _save(self, n_estimators: int) -> None:
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, self.model_path)

        config = {
            "model_type":           "RandomForestClassifier",
            "n_estimators":         n_estimators,
            "random_state":         self.random_state,
            "confidence_threshold": self.confidence_threshold,
            "classes":              CLASSES,
            "n_features":           TOTAL_FEATURES,
            "feature_config":       get_feature_config(),
            "n_train":              self.n_train,
            "n_test":               self.n_test,
            "data_mode":            "synthetic",
            "evaluation":           self.evaluation_results,
            "model_comparison":     self.model_comparison,
            "top_features":         self.top_features,
            "disclaimer": (
                "Model trained exclusively on synthetic EEG-like signals. "
                "Does not establish real brain-to-speech decoding accuracy."
            ),
        }
        self.config_path.write_text(json.dumps(config, indent=2))
        logger.info("Model saved to %s", self.model_path)

    def load(self) -> bool:
        """Load trained model and metadata from disk, verifying schema compatibility."""
        if not self.model_path.exists():
            logger.warning("Model file not found: %s", self.model_path)
            return False
        try:
            self.model = joblib.load(self.model_path)
            if self.config_path.exists():
                config = json.loads(self.config_path.read_text())
                # Verify feature count schema
                if config.get("n_features") != TOTAL_FEATURES:
                    logger.error(
                        "Schema mismatch: expected %d features, file has %s",
                        TOTAL_FEATURES, config.get("n_features"),
                    )
                    return False
                self.n_train = config.get("n_train", 0)
                self.n_test  = config.get("n_test",  0)
                self.evaluation_results = config.get("evaluation")
                self.model_comparison = config.get("model_comparison")
                self.top_features = config.get("top_features")
                if "confidence_threshold" in config:
                    self.confidence_threshold = float(config["confidence_threshold"])

            self.model_loaded = True
            logger.info("Model loaded from %s", self.model_path)
            return True
        except Exception as exc:
            logger.error("Failed to load model: %s", exc)
            return False

    def ensure_ready(self) -> None:
        """Load model if available; otherwise perform initial baseline training."""
        if self.model_loaded:
            return
        if not self.load():
            logger.info("No saved model found — training baseline now …")
            self.train()

    # ------------------------------------------------------------------
    # Inference & Safety Thresholding
    # ------------------------------------------------------------------

    def predict(self, feature_vector: np.ndarray) -> Dict[str, Any]:
        """
        Perform inference on an extracted feature vector with confidence scoring.

        Returns
        -------
        dict with:
            prediction_id, predicted_class, class_index, scores,
            confidence, is_uncertain, uncertainty_reason,
            inference_time_ms, mode, status, timestamp
        """
        if not self.model_loaded or self.model is None:
            raise RuntimeError("Model is not loaded. Call ensure_ready() first.")

        fv = np.array(feature_vector, dtype=np.float64).reshape(1, -1)

        if fv.shape[1] != TOTAL_FEATURES:
            raise ValueError(
                f"Feature vector length {fv.shape[1]} does not match expected {TOTAL_FEATURES}."
            )

        prediction_id = f"pred_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"
        t0 = time.perf_counter()

        class_idx = int(self.model.predict(fv)[0])
        probas    = self.model.predict_proba(fv)[0]
        inf_time  = (time.perf_counter() - t0) * 1000.0

        predicted_class = CLASSES[class_idx]
        scores = {
            cls: round(float(probas[i]), 4)
            for i, cls in enumerate(CLASSES)
        }

        top_confidence = float(probas[class_idx])
        is_uncertain = top_confidence < self.confidence_threshold
        uncertainty_reason = (
            f"Confidence {top_confidence:.2f} is below threshold {self.confidence_threshold:.2f}"
            if is_uncertain else None
        )

        return {
            "prediction_id":      prediction_id,
            "predicted_class":    predicted_class,
            "class_index":        class_idx,
            "scores":             scores,
            "confidence":         round(top_confidence, 4),
            "confidence_threshold": self.confidence_threshold,
            "is_uncertain":       is_uncertain,
            "uncertainty_reason": uncertainty_reason,
            "inference_time_ms":  round(inf_time, 3),
            "mode":               "synthetic",
            "score_interpretation": "Estimated decision-tree vote distribution (not calibrated clinical probability)",
            "timestamp":          time.time(),
            "status":             "completed",
        }

    def get_evaluation_results(self) -> Dict[str, Any]:
        """Return cached evaluation results and benchmark comparisons."""
        if self.evaluation_results:
            return self.evaluation_results

        if self.config_path.exists():
            try:
                config = json.loads(self.config_path.read_text())
                return config.get("evaluation", {
                    "note": "Evaluation metrics available after model training.",
                    "disclaimer": config.get("disclaimer", ""),
                })
            except Exception:
                pass

        return {"note": "Evaluation metrics not yet available. Run training."}

    def get_model_info(self) -> Dict[str, Any]:
        """Return architecture and parameter metadata for display."""
        info: Dict[str, Any] = {
            "model_loaded":          self.model_loaded,
            "model_type":            "RandomForestClassifier",
            "n_features":            TOTAL_FEATURES,
            "classes":               CLASSES,
            "data_mode":             "synthetic",
            "confidence_threshold":  self.confidence_threshold,
        }
        if self.model_loaded and self.model is not None:
            info["n_estimators"] = self.model.n_estimators
        if self.model_comparison:
            info["model_comparison"] = self.model_comparison
        if self.top_features:
            info["top_features"] = self.top_features
        return info
