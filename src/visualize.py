"""
Visualization Utilities for Gas Tube Detector.

Provides plotting functions for:
  - Color distribution analysis
  - Model performance metrics
  - Prediction result overlays
  - Detection limit curves
"""

import os
import sys
import numpy as np
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import GAS_PROFILES, GAS_LABELS, STATIC_DIR


def plot_gas_color_map(save_path: str = None) -> str:
    """Plot the characteristic color map for each gas type."""
    fig, axes = plt.subplots(1, len(GAS_LABELS), figsize=(14, 3))
    fig.suptitle("Gas Type → Characteristic Color Reaction", fontsize=14, fontweight="bold")

    for ax, gas_key in zip(axes, GAS_LABELS):
        profile = GAS_PROFILES[gas_key]
        h, s, v = profile["hsv_center"]
        hsv_img = np.full((50, 80, 3), [h, s, v], dtype=np.uint8)
        rgb_img = cv2.cvtColor(hsv_img, cv2.COLOR_HSV2RGB)

        ax.imshow(rgb_img)
        ax.set_title(f"{profile['formula']}\n{profile['color_name']}", fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(STATIC_DIR, "gas_color_map.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path


def plot_confusion_matrix(cm: list, labels: list, save_path: str = None) -> str:
    """Plot a confusion matrix heatmap."""
    cm_arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
    ax.set_title("Gas Classification — Confusion Matrix", fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=ax)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    for i in range(len(labels)):
        for j in range(len(labels)):
            color = "white" if cm_arr[i, j] > cm_arr.max() / 2 else "black"
            ax.text(j, i, str(cm_arr[i, j]), ha="center", va="center", color=color, fontsize=11)

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(STATIC_DIR, "confusion_matrix.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path


def plot_detection_limits(save_path: str = None) -> str:
    """Plot detection limit vs sample volume curve (from presentation data)."""
    volumes_ml = [100, 1000, 10000, 100000]
    lod_ppm = [10, 1, 0.01, 0.002]
    labels = ["Hand Pump\n100 mL", "1 L Electric\nPump", "10 L Electric\nPump", "100 L\nSample"]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(volumes_ml, lod_ppm, "bo-", linewidth=2, markersize=10)

    for x, y, label in zip(volumes_ml, lod_ppm, labels):
        ax.annotate(
            f"{label}\n({y} ppm)",
            (x, y),
            textcoords="offset points",
            xytext=(0, 20),
            ha="center",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="gray"),
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Sample Volume (mL)", fontsize=12)
    ax.set_ylabel("Limit of Detection (ppm)", fontsize=12)
    ax.set_title("Detection Limit vs. Sample Volume", fontsize=14, fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(STATIC_DIR, "detection_limits.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path


def plot_prediction_overlay(image: np.ndarray, result: dict, save_path: str = None) -> str:
    """
    Create an annotated image showing the prediction result overlaid on the tube.
    """
    img = image.copy()
    h, w = img.shape[:2]

    # Draw prediction info box
    info_height = 120
    canvas = np.ones((h + info_height, w, 3), dtype=np.uint8) * 255
    canvas[:h, :w] = img

    gas_text = f"Gas: {result['gas_name']} ({result['formula']})"
    conc_text = f"Concentration: {result['concentration_ppm']:.1f} ppm"
    conf_text = f"Confidence: {result['confidence'] * 100:.1f}%"
    danger_text = f"Danger Level: {result['danger_level']}"

    danger_colors = {
        "Low": (0, 180, 0),
        "Moderate": (0, 180, 255),
        "High": (0, 100, 255),
        "Critical": (0, 0, 255),
    }
    danger_color = danger_colors.get(result["danger_level"], (0, 0, 0))

    y_offset = h + 20
    cv2.putText(canvas, gas_text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(canvas, conc_text, (10, y_offset + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(canvas, conf_text, (10, y_offset + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(canvas, danger_text, (10, y_offset + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, danger_color, 2)

    if save_path is None:
        save_path = os.path.join(STATIC_DIR, "prediction_overlay.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, canvas)
    return save_path


def plot_feature_importance(importances: np.ndarray, feature_names: list, save_path: str = None) -> str:
    """Plot feature importance bar chart."""
    indices = np.argsort(importances)[::-1]
    sorted_names = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(range(len(sorted_names)), sorted_importances, color="steelblue")
    ax.set_yticks(range(len(sorted_names)))
    ax.set_yticklabels(sorted_names)
    ax.invert_yaxis()
    ax.set_xlabel("Importance Score")
    ax.set_title("Feature Importance for Gas Classification", fontsize=13, fontweight="bold")
    plt.tight_layout()

    if save_path is None:
        save_path = os.path.join(STATIC_DIR, "feature_importance.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path
