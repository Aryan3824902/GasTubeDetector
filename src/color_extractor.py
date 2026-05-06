"""
Color Feature Extractor for Gas Tube Detector.

Extracts colorimetric features from gas tube images using HSV and RGB
color spaces. Features include statistical moments, histogram peaks,
color ratios, and spatial color distribution along the tube length.
"""

import numpy as np
import cv2
from typing import Optional


def extract_color_features(
    image: np.ndarray,
    roi: Optional[tuple] = None,
) -> dict:
    """
    Extract comprehensive color features from a gas tube image.

    Parameters
    ----------
    image : np.ndarray
        BGR image of a gas tube.
    roi : tuple, optional
        Region of interest as (x, y, w, h). If None, uses full image.

    Returns
    -------
    dict
        Dictionary of extracted color features.
    """
    if roi is not None:
        x, y, w, h = roi
        img = image[y : y + h, x : x + w]
    else:
        img = image

    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    features = {}

    # --- HSV statistics ---
    for ch, name in enumerate(["h", "s", "v"]):
        channel = img_hsv[:, :, ch].astype(np.float64)
        features[f"mean_{name}"] = round(channel.mean(), 2)
        features[f"std_{name}"] = round(channel.std(), 2)
        features[f"median_{name}"] = round(float(np.median(channel)), 2)
        features[f"skew_{name}"] = round(_skewness(channel), 4)
        features[f"kurtosis_{name}"] = round(_kurtosis(channel), 4)

    # --- RGB statistics ---
    for ch, name in enumerate(["r", "g", "b"]):
        channel = img_rgb[:, :, ch].astype(np.float64)
        features[f"mean_{name}"] = round(channel.mean(), 2)
        features[f"std_{name}"] = round(channel.std(), 2)

    # --- Dominant color (HSV histogram peaks) ---
    h_hist = np.bincount(img_hsv[:, :, 0].ravel(), minlength=180)
    s_hist = np.bincount(img_hsv[:, :, 1].ravel(), minlength=256)
    v_hist = np.bincount(img_hsv[:, :, 2].ravel(), minlength=256)
    features["dominant_h"] = int(np.argmax(h_hist))
    features["dominant_s"] = int(np.argmax(s_hist))
    features["dominant_v"] = int(np.argmax(v_hist))

    # --- Color ratios ---
    r_mean = features["mean_r"]
    g_mean = features["mean_g"]
    b_mean = features["mean_b"]
    total = r_mean + g_mean + b_mean + 1e-8
    features["r_ratio"] = round(r_mean / total, 4)
    features["g_ratio"] = round(g_mean / total, 4)
    features["b_ratio"] = round(b_mean / total, 4)

    # --- Spatial color gradient along tube length ---
    width = img_hsv.shape[1]
    if width >= 4:
        quarter = width // 4
        left_quarter = img_hsv[:, :quarter, :]
        right_quarter = img_hsv[:, -quarter:, :]
        features["gradient_h"] = round(
            float(left_quarter[:, :, 0].mean() - right_quarter[:, :, 0].mean()), 2
        )
        features["gradient_s"] = round(
            float(left_quarter[:, :, 1].mean() - right_quarter[:, :, 1].mean()), 2
        )
        features["gradient_v"] = round(
            float(left_quarter[:, :, 2].mean() - right_quarter[:, :, 2].mean()), 2
        )
    else:
        features["gradient_h"] = 0.0
        features["gradient_s"] = 0.0
        features["gradient_v"] = 0.0

    # --- Reacted length estimation ---
    features["reacted_length_frac"] = _estimate_reacted_length(img_hsv)

    return features


def _skewness(arr: np.ndarray) -> float:
    """Compute skewness of a flattened array."""
    flat = arr.ravel()
    n = len(flat)
    if n < 3:
        return 0.0
    mean = flat.mean()
    std = flat.std()
    if std < 1e-8:
        return 0.0
    return float(((flat - mean) ** 3).mean() / (std ** 3))


def _kurtosis(arr: np.ndarray) -> float:
    """Compute excess kurtosis of a flattened array."""
    flat = arr.ravel()
    n = len(flat)
    if n < 4:
        return 0.0
    mean = flat.mean()
    std = flat.std()
    if std < 1e-8:
        return 0.0
    return float(((flat - mean) ** 4).mean() / (std ** 4) - 3.0)


def _estimate_reacted_length(img_hsv: np.ndarray) -> float:
    """
    Estimate the fraction of the tube that has reacted (discolored)
    by analyzing saturation changes along the horizontal axis.
    """
    sat_profile = img_hsv[:, :, 1].mean(axis=0)
    width = len(sat_profile)
    if width < 2:
        return 0.0

    # Threshold: the unreacted region has low saturation
    threshold = sat_profile.min() + (sat_profile.max() - sat_profile.min()) * 0.3

    # Find the rightmost column where saturation exceeds the threshold
    reacted_cols = np.where(sat_profile > threshold)[0]
    if len(reacted_cols) == 0:
        return 0.0

    rightmost = reacted_cols.max()
    return round(rightmost / width, 4)


def extract_features_from_file(image_path: str, roi: Optional[tuple] = None) -> dict:
    """Load an image file and extract color features."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    return extract_color_features(img, roi=roi)
