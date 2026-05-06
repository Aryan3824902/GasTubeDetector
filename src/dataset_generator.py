"""
Synthetic Dataset Generator for Gas Tube Detector.

Generates synthetic gas tube images and their corresponding feature vectors
by simulating colorimetric reactions for different gas types at varying
concentrations. The color intensity/spread is proportional to concentration.
"""

import os
import numpy as np
import cv2
import pandas as pd
from typing import Optional

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    GAS_PROFILES,
    GAS_LABELS,
    SYNTHETIC_DIR,
    SYNTHETIC_SAMPLES_PER_GAS,
    TUBE_IMG_WIDTH,
    TUBE_IMG_HEIGHT,
    RANDOM_STATE,
)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def generate_tube_image(
    gas_key: str,
    concentration_frac: float,
    noise_level: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Generate a synthetic gas tube image (BGR) simulating the color reaction.

    Parameters
    ----------
    gas_key : str
        Key from GAS_PROFILES (e.g. "H2S").
    concentration_frac : float
        Fractional concentration 0..1 (0 = no gas, 1 = max_ppm for that gas).
    noise_level : float
        Standard deviation of Gaussian noise added to simulate real conditions.
    rng : np.random.Generator, optional
        Random number generator for reproducibility.

    Returns
    -------
    np.ndarray
        BGR image of shape (TUBE_IMG_HEIGHT, TUBE_IMG_WIDTH, 3).
    """
    if rng is None:
        rng = np.random.default_rng(RANDOM_STATE)

    profile = GAS_PROFILES[gas_key]
    hc, sc, vc = profile["hsv_center"]
    hs, ss, vs = profile["hsv_spread"]

    # Unreacted reagent is a pale off-white / light gray
    unreacted_hsv = np.array([30, 20, 220], dtype=np.float64)

    # Reacted color — shift toward profile center proportional to concentration
    reacted_h = _clamp(hc + rng.normal(0, hs * 0.3), 0, 179)
    reacted_s = _clamp(
        sc * concentration_frac + rng.normal(0, ss * 0.2), 0, 255
    )
    reacted_v = _clamp(
        vc + (255 - vc) * (1 - concentration_frac) + rng.normal(0, vs * 0.2),
        0,
        255,
    )
    reacted_hsv = np.array([reacted_h, reacted_s, reacted_v], dtype=np.float64)

    # Build the tube image as a horizontal gradient
    img_hsv = np.zeros((TUBE_IMG_HEIGHT, TUBE_IMG_WIDTH, 3), dtype=np.uint8)

    # The discolored (reacted) region length is proportional to concentration
    reacted_length = int(TUBE_IMG_WIDTH * concentration_frac * 0.85)
    transition_zone = max(10, int(TUBE_IMG_WIDTH * 0.05))

    for x in range(TUBE_IMG_WIDTH):
        if x < reacted_length:
            pixel = reacted_hsv.copy()
        elif x < reacted_length + transition_zone:
            alpha = (x - reacted_length) / transition_zone
            pixel = reacted_hsv * (1 - alpha) + unreacted_hsv * alpha
        else:
            pixel = unreacted_hsv.copy()

        # Add per-pixel noise
        pixel += rng.normal(0, noise_level * 20, size=3)
        pixel[0] = _clamp(pixel[0], 0, 179)
        pixel[1] = _clamp(pixel[1], 0, 255)
        pixel[2] = _clamp(pixel[2], 0, 255)

        img_hsv[:, x, :] = pixel.astype(np.uint8)

    # Add slight vertical variation
    for y in range(TUBE_IMG_HEIGHT):
        shift = rng.normal(0, 3, size=3)
        row = img_hsv[y].astype(np.float64) + shift
        row[:, 0] = np.clip(row[:, 0], 0, 179)
        row[:, 1:] = np.clip(row[:, 1:], 0, 255)
        img_hsv[y] = row.astype(np.uint8)

    img_bgr = cv2.cvtColor(img_hsv, cv2.COLOR_HSV2BGR)

    # Draw tube outline
    cv2.rectangle(img_bgr, (0, 0), (TUBE_IMG_WIDTH - 1, TUBE_IMG_HEIGHT - 1), (180, 180, 180), 2)

    return img_bgr


def generate_dataset(
    samples_per_gas: int = SYNTHETIC_SAMPLES_PER_GAS,
    save_images: bool = True,
    output_dir: str = SYNTHETIC_DIR,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Generate a full synthetic dataset of gas tube images and feature records.

    Returns a DataFrame with columns:
        gas_type, concentration_ppm, concentration_frac,
        mean_h, mean_s, mean_v, std_h, std_s, std_v,
        dominant_h, dominant_s, dominant_v,
        reacted_length_frac, image_path
    """
    rng = np.random.default_rng(seed)
    os.makedirs(output_dir, exist_ok=True)

    records = []

    for gas_key in GAS_LABELS:
        profile = GAS_PROFILES[gas_key]
        img_dir = os.path.join(output_dir, gas_key)
        if save_images:
            os.makedirs(img_dir, exist_ok=True)

        for i in range(samples_per_gas):
            conc_frac = rng.uniform(0.05, 1.0)
            conc_ppm = conc_frac * profile["max_ppm"]

            img = generate_tube_image(gas_key, conc_frac, rng=rng)

            img_path = ""
            if save_images:
                fname = f"{gas_key}_{i:04d}_{conc_ppm:.1f}ppm.png"
                img_path = os.path.join(img_dir, fname)
                cv2.imwrite(img_path, img)

            # Extract quick color features from the reacted region
            img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            reacted_region = img_hsv[:, : max(1, int(TUBE_IMG_WIDTH * conc_frac * 0.85)), :]

            mean_h, mean_s, mean_v = reacted_region.mean(axis=(0, 1))
            std_h, std_s, std_v = reacted_region.std(axis=(0, 1))

            # Dominant color via histogram peak
            h_hist = np.bincount(reacted_region[:, :, 0].ravel(), minlength=180)
            s_hist = np.bincount(reacted_region[:, :, 1].ravel(), minlength=256)
            v_hist = np.bincount(reacted_region[:, :, 2].ravel(), minlength=256)
            dominant_h = int(np.argmax(h_hist))
            dominant_s = int(np.argmax(s_hist))
            dominant_v = int(np.argmax(v_hist))

            records.append(
                {
                    "gas_type": gas_key,
                    "concentration_ppm": round(conc_ppm, 2),
                    "concentration_frac": round(conc_frac, 4),
                    "mean_h": round(mean_h, 2),
                    "mean_s": round(mean_s, 2),
                    "mean_v": round(mean_v, 2),
                    "std_h": round(std_h, 2),
                    "std_s": round(std_s, 2),
                    "std_v": round(std_v, 2),
                    "dominant_h": dominant_h,
                    "dominant_s": dominant_s,
                    "dominant_v": dominant_v,
                    "reacted_length_frac": round(conc_frac * 0.85, 4),
                    "image_path": img_path,
                }
            )

    df = pd.DataFrame(records)
    csv_path = os.path.join(output_dir, "dataset.csv")
    df.to_csv(csv_path, index=False)
    print(f"Dataset saved: {len(df)} samples -> {csv_path}")
    return df


if __name__ == "__main__":
    df = generate_dataset()
    print(df.head())
    print(f"\nGas type distribution:\n{df['gas_type'].value_counts()}")
