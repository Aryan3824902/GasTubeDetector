"""
Prediction Module for Gas Tube Detector.

Provides a simple interface to load trained models and predict gas type
and concentration from an image file or extracted features.
"""

import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import MODEL_DIR
from src.color_extractor import extract_color_features, extract_features_from_file
from src.model import GasTubePredictor


def predict_from_image(image_path: str, model_dir: str = MODEL_DIR) -> dict:
    """
    Predict gas type and concentration from a gas tube image file.

    Parameters
    ----------
    image_path : str
        Path to the gas tube image.
    model_dir : str
        Directory containing saved models.

    Returns
    -------
    dict with prediction results.
    """
    features = extract_features_from_file(image_path)
    predictor = GasTubePredictor.load(model_dir)
    result = predictor.predict(features)
    result["image_path"] = image_path
    result["features"] = features
    return result


def predict_from_array(image: np.ndarray, model_dir: str = MODEL_DIR) -> dict:
    """
    Predict gas type and concentration from a BGR image array.

    Parameters
    ----------
    image : np.ndarray
        BGR image of a gas tube.
    model_dir : str
        Directory containing saved models.

    Returns
    -------
    dict with prediction results.
    """
    features = extract_color_features(image)
    predictor = GasTubePredictor.load(model_dir)
    result = predictor.predict(features)
    result["features"] = features
    return result


def predict_batch(image_paths: list, model_dir: str = MODEL_DIR) -> list:
    """Predict for multiple images."""
    predictor = GasTubePredictor.load(model_dir)
    results = []
    for path in image_paths:
        features = extract_features_from_file(path)
        result = predictor.predict(features)
        result["image_path"] = path
        results.append(result)
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Gas Tube Detector — Predict")
    parser.add_argument("image", help="Path to gas tube image")
    parser.add_argument("--model-dir", default=MODEL_DIR, help="Model directory")
    args = parser.parse_args()

    result = predict_from_image(args.image, args.model_dir)
    print(f"\nGas Type:        {result['gas_name']} ({result['formula']})")
    print(f"Confidence:      {result['confidence'] * 100:.1f}%")
    print(f"Concentration:   {result['concentration_ppm']:.2f} ppm")
    print(f"Danger Level:    {result['danger_level']}")
    print(f"Reagent Used:    {result['reagent']}")
