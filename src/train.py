"""
Training Pipeline for Gas Tube Detector.

Generates synthetic data, trains the classifier and regressor, evaluates
performance, and saves the trained models.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import SYNTHETIC_DIR, MODEL_DIR, SYNTHETIC_SAMPLES_PER_GAS
from src.dataset_generator import generate_dataset
from src.model import GasClassifier, ConcentrationRegressor, FEATURE_COLS


def train_pipeline(
    samples_per_gas: int = SYNTHETIC_SAMPLES_PER_GAS,
    save_images: bool = True,
) -> dict:
    """
    Full training pipeline:
    1. Generate synthetic dataset
    2. Train gas classifier
    3. Train concentration regressor
    4. Save models and metrics

    Returns dict with training metrics.
    """
    print("=" * 60)
    print("GAS TUBE DETECTOR — TRAINING PIPELINE")
    print("=" * 60)

    # Step 1: Generate dataset
    print("\n[1/4] Generating synthetic dataset...")
    df = generate_dataset(samples_per_gas=samples_per_gas, save_images=save_images)
    print(f"  Total samples: {len(df)}")
    print(f"  Gas types: {df['gas_type'].nunique()}")
    print(f"  Features: {FEATURE_COLS}")

    # Prepare feature matrix
    X = df[FEATURE_COLS].values
    y_gas = df["gas_type"].values
    y_ppm = df["concentration_ppm"].values

    # Step 2: Train classifier
    print("\n[2/4] Training gas type classifier (RF + MLP ensemble)...")
    classifier = GasClassifier()
    clf_metrics = classifier.fit(X, y_gas)
    print(f"  Random Forest accuracy:  {clf_metrics['rf_accuracy']}")
    print(f"  Neural Network accuracy: {clf_metrics['nn_accuracy']}")
    print(f"  Ensemble accuracy:       {clf_metrics['ensemble_accuracy']}")

    # Step 3: Train regressor
    print("\n[3/4] Training concentration regressor (Gradient Boosting)...")
    regressor = ConcentrationRegressor()
    reg_metrics = regressor.fit(X, y_gas, y_ppm)
    print(f"  MAE:  {reg_metrics['mae']} ppm")
    print(f"  RMSE: {reg_metrics['rmse']} ppm")
    print(f"  R²:   {reg_metrics['r2_score']}")

    # Step 4: Save models
    print("\n[4/4] Saving trained models...")
    classifier.save()
    regressor.save()
    print(f"  Models saved to: {MODEL_DIR}")

    # Save metrics
    metrics = {
        "classification": clf_metrics,
        "regression": reg_metrics,
        "dataset_size": len(df),
        "samples_per_gas": samples_per_gas,
    }
    # Convert numpy types for JSON serialization
    metrics_path = os.path.join(MODEL_DIR, "training_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    print(f"  Metrics saved to: {metrics_path}")

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)

    return metrics


if __name__ == "__main__":
    metrics = train_pipeline()
    print("\nFinal Metrics:")
    print(json.dumps(metrics, indent=2, default=str))
