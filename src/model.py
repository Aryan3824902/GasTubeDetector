"""
ML Models for Gas Tube Detector.

Provides:
  - GasClassifier: identifies gas type from color features (Random Forest)
  - ConcentrationRegressor: predicts ppm concentration (Gradient Boosting)
  - GasTubePredictor: unified predictor wrapping both models
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    r2_score,
)

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    GAS_LABELS,
    GAS_PROFILES,
    MODEL_DIR,
    RANDOM_STATE,
    TEST_SPLIT,
    RF_N_ESTIMATORS,
    NN_HIDDEN_LAYERS,
    NN_MAX_ITER,
)

FEATURE_COLS = [
    "mean_h", "mean_s", "mean_v",
    "std_h", "std_s", "std_v",
    "dominant_h", "dominant_s", "dominant_v",
    "reacted_length_frac",
]


class GasClassifier:
    """Classifies gas type from color features using an ensemble approach."""

    def __init__(self):
        self.rf = RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS,
            random_state=RANDOM_STATE,
            class_weight="balanced",
        )
        self.nn = MLPClassifier(
            hidden_layer_sizes=NN_HIDDEN_LAYERS,
            max_iter=NN_MAX_ITER,
            random_state=RANDOM_STATE,
            early_stopping=True,
            validation_fraction=0.15,
        )
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> dict:
        y_encoded = self.label_encoder.fit_transform(y)
        X_scaled = self.scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_encoded, test_size=TEST_SPLIT, random_state=RANDOM_STATE, stratify=y_encoded
        )

        self.rf.fit(X_train, y_train)
        self.nn.fit(X_train, y_train)

        # Evaluate both
        rf_acc = self.rf.score(X_test, y_test)
        nn_acc = self.nn.score(X_test, y_test)

        y_pred_rf = self.rf.predict(X_test)
        y_pred_nn = self.nn.predict(X_test)

        # Ensemble: majority vote (simple average of probabilities)
        rf_proba = self.rf.predict_proba(X_test)
        nn_proba = self.nn.predict_proba(X_test)
        ensemble_proba = (rf_proba + nn_proba) / 2
        y_pred_ensemble = ensemble_proba.argmax(axis=1)
        ensemble_acc = (y_pred_ensemble == y_test).mean()

        self.is_fitted = True

        report = classification_report(
            y_test, y_pred_ensemble,
            target_names=self.label_encoder.classes_,
            output_dict=True,
        )
        cm = confusion_matrix(y_test, y_pred_ensemble)

        return {
            "rf_accuracy": round(rf_acc, 4),
            "nn_accuracy": round(nn_acc, 4),
            "ensemble_accuracy": round(ensemble_acc, 4),
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
        }

    def predict(self, X: np.ndarray) -> tuple:
        """Returns (predicted_labels, confidence_scores)."""
        X_scaled = self.scaler.transform(X)
        rf_proba = self.rf.predict_proba(X_scaled)
        nn_proba = self.nn.predict_proba(X_scaled)
        ensemble_proba = (rf_proba + nn_proba) / 2

        pred_idx = ensemble_proba.argmax(axis=1)
        confidence = ensemble_proba.max(axis=1)
        labels = self.label_encoder.inverse_transform(pred_idx)

        return labels, confidence

    def save(self, path: str = MODEL_DIR):
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "gas_classifier.pkl"), "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str = MODEL_DIR) -> "GasClassifier":
        with open(os.path.join(path, "gas_classifier.pkl"), "rb") as f:
            return pickle.load(f)


class ConcentrationRegressor:
    """Predicts gas concentration (ppm) from color features + gas type."""

    def __init__(self):
        self.model = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
        )
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.is_fitted = False

    def _prepare_features(self, X: np.ndarray, gas_types: np.ndarray) -> np.ndarray:
        gas_encoded = self.label_encoder.transform(gas_types).reshape(-1, 1)
        return np.hstack([X, gas_encoded])

    def fit(self, X: np.ndarray, gas_types: np.ndarray, y_ppm: np.ndarray) -> dict:
        self.label_encoder.fit(GAS_LABELS)
        X_full = self._prepare_features(X, gas_types)
        X_scaled = self.scaler.fit_transform(X_full)

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_ppm, test_size=TEST_SPLIT, random_state=RANDOM_STATE
        )

        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)

        self.is_fitted = True

        return {
            "mae": round(mean_absolute_error(y_test, y_pred), 2),
            "r2_score": round(r2_score(y_test, y_pred), 4),
            "rmse": round(np.sqrt(((y_test - y_pred) ** 2).mean()), 2),
        }

    def predict(self, X: np.ndarray, gas_types: np.ndarray) -> np.ndarray:
        X_full = self._prepare_features(X, gas_types)
        X_scaled = self.scaler.transform(X_full)
        return self.model.predict(X_scaled)

    def save(self, path: str = MODEL_DIR):
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "concentration_regressor.pkl"), "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str = MODEL_DIR) -> "ConcentrationRegressor":
        with open(os.path.join(path, "concentration_regressor.pkl"), "rb") as f:
            return pickle.load(f)


class GasTubePredictor:
    """
    Unified predictor: takes color features and returns gas type + concentration.
    """

    def __init__(self, classifier: GasClassifier, regressor: ConcentrationRegressor):
        self.classifier = classifier
        self.regressor = regressor

    def predict(self, features: dict) -> dict:
        """
        Predict gas type and concentration from extracted color features.

        Parameters
        ----------
        features : dict
            Output of color_extractor.extract_color_features().

        Returns
        -------
        dict with keys: gas_type, gas_name, formula, confidence,
                        concentration_ppm, danger_level, reagent
        """
        X = np.array([[features.get(col, 0.0) for col in FEATURE_COLS]])

        gas_labels, confidences = self.classifier.predict(X)
        gas_type = gas_labels[0]
        confidence = float(confidences[0])

        conc_ppm = float(self.regressor.predict(X, gas_labels)[0])
        conc_ppm = max(0.0, conc_ppm)

        profile = GAS_PROFILES[gas_type]
        max_ppm = profile["max_ppm"]
        danger_ratio = conc_ppm / max_ppm

        if danger_ratio < 0.25:
            danger_level = "Low"
        elif danger_ratio < 0.50:
            danger_level = "Moderate"
        elif danger_ratio < 0.75:
            danger_level = "High"
        else:
            danger_level = "Critical"

        return {
            "gas_type": gas_type,
            "gas_name": profile["name"],
            "formula": profile["formula"],
            "confidence": round(confidence, 4),
            "concentration_ppm": round(conc_ppm, 2),
            "max_ppm": max_ppm,
            "danger_level": danger_level,
            "reagent": profile["reagent"],
            "color_name": profile["color_name"],
        }

    @staticmethod
    def load(path: str = MODEL_DIR) -> "GasTubePredictor":
        clf = GasClassifier.load(path)
        reg = ConcentrationRegressor.load(path)
        return GasTubePredictor(clf, reg)
