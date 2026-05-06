"""
Tests for Gas Tube Detector pipeline.
"""

import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import GAS_PROFILES, GAS_LABELS, TUBE_IMG_WIDTH, TUBE_IMG_HEIGHT
from src.dataset_generator import generate_tube_image
from src.color_extractor import extract_color_features
from src.model import GasClassifier, ConcentrationRegressor, GasTubePredictor, FEATURE_COLS


class TestDatasetGenerator:
    def test_generate_tube_image_shape(self):
        img = generate_tube_image("H2S", 0.5)
        assert img.shape == (TUBE_IMG_HEIGHT, TUBE_IMG_WIDTH, 3)

    def test_generate_tube_image_all_gases(self):
        for gas in GAS_LABELS:
            img = generate_tube_image(gas, 0.5)
            assert img.shape == (TUBE_IMG_HEIGHT, TUBE_IMG_WIDTH, 3)
            assert img.dtype == np.uint8

    def test_generate_tube_image_concentration_range(self):
        for conc in [0.05, 0.25, 0.5, 0.75, 1.0]:
            img = generate_tube_image("SO2", conc)
            assert img is not None


class TestColorExtractor:
    def test_extract_features_keys(self):
        img = generate_tube_image("CO", 0.6)
        features = extract_color_features(img)
        for key in ["mean_h", "mean_s", "mean_v", "std_h", "std_s", "std_v",
                     "dominant_h", "dominant_s", "dominant_v",
                     "r_ratio", "g_ratio", "b_ratio",
                     "gradient_h", "gradient_s", "gradient_v",
                     "reacted_length_frac"]:
            assert key in features, f"Missing feature: {key}"

    def test_extract_features_value_ranges(self):
        img = generate_tube_image("NH3", 0.8)
        features = extract_color_features(img)
        assert 0 <= features["mean_h"] <= 179
        assert 0 <= features["mean_s"] <= 255
        assert 0 <= features["mean_v"] <= 255
        assert 0 <= features["reacted_length_frac"] <= 1.0

    def test_features_differ_by_gas(self):
        feat_h2s = extract_color_features(generate_tube_image("H2S", 0.7))
        feat_so2 = extract_color_features(generate_tube_image("SO2", 0.7))
        assert feat_h2s["mean_h"] != feat_so2["mean_h"]


class TestModels:
    @pytest.fixture(scope="class")
    def trained_models(self):
        """Train models on a small synthetic dataset for testing."""
        from src.dataset_generator import generate_dataset
        import tempfile

        tmpdir = tempfile.mkdtemp()
        df = generate_dataset(samples_per_gas=50, save_images=False, output_dir=tmpdir)

        X = df[FEATURE_COLS].values
        y_gas = df["gas_type"].values
        y_ppm = df["concentration_ppm"].values

        clf = GasClassifier()
        clf_metrics = clf.fit(X, y_gas)

        reg = ConcentrationRegressor()
        reg_metrics = reg.fit(X, y_gas, y_ppm)

        return clf, reg, clf_metrics, reg_metrics, tmpdir

    def test_classifier_accuracy(self, trained_models):
        clf, _, clf_metrics, _, _ = trained_models
        assert clf_metrics["ensemble_accuracy"] > 0.80

    def test_regressor_r2(self, trained_models):
        _, reg, _, reg_metrics, _ = trained_models
        assert reg_metrics["r2_score"] > 0.70

    def test_predictor_end_to_end(self, trained_models):
        clf, reg, _, _, _ = trained_models
        predictor = GasTubePredictor(clf, reg)

        img = generate_tube_image("Cl2", 0.6)
        features = extract_color_features(img)
        result = predictor.predict(features)

        assert "gas_type" in result
        assert "concentration_ppm" in result
        assert "danger_level" in result
        assert result["concentration_ppm"] >= 0

    def test_save_and_load(self, trained_models):
        clf, reg, _, _, tmpdir = trained_models
        model_dir = os.path.join(tmpdir, "models")
        clf.save(model_dir)
        reg.save(model_dir)

        loaded_clf = GasClassifier.load(model_dir)
        loaded_reg = ConcentrationRegressor.load(model_dir)
        assert loaded_clf.is_fitted
        assert loaded_reg.is_fitted


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
