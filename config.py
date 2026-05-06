"""
Gas Tube Detector — Configuration
Defines gas types, their characteristic color ranges, and model parameters.
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
SYNTHETIC_DIR = os.path.join(DATA_DIR, "synthetic")
MODEL_DIR = os.path.join(BASE_DIR, "models")
STATIC_DIR = os.path.join(BASE_DIR, "static")

# Each gas produces a characteristic color change in the reagent tube.
# Colors are defined in HSV ranges: (H, S, V) where H is 0-179, S/V 0-255.
GAS_PROFILES = {
    "H2S": {
        "name": "Hydrogen Sulfide",
        "formula": "H₂S",
        "color_name": "Black/Dark Brown",
        "hsv_center": (15, 80, 40),
        "hsv_spread": (10, 40, 30),
        "reagent": "Lead acetate",
        "max_ppm": 100,
    },
    "SO2": {
        "name": "Sulfur Dioxide",
        "formula": "SO₂",
        "color_name": "Blue/Purple",
        "hsv_center": (130, 160, 140),
        "hsv_spread": (15, 50, 40),
        "reagent": "Iodine starch",
        "max_ppm": 200,
    },
    "CO": {
        "name": "Carbon Monoxide",
        "formula": "CO",
        "color_name": "Brown/Dark Brown",
        "hsv_center": (18, 140, 90),
        "hsv_spread": (8, 40, 35),
        "reagent": "Palladium chloride",
        "max_ppm": 500,
    },
    "NH3": {
        "name": "Ammonia",
        "formula": "NH₃",
        "color_name": "Yellow-Green",
        "hsv_center": (45, 170, 180),
        "hsv_spread": (15, 45, 35),
        "reagent": "Bromophenol blue",
        "max_ppm": 300,
    },
    "Cl2": {
        "name": "Chlorine",
        "formula": "Cl₂",
        "color_name": "Yellow-Orange",
        "hsv_center": (25, 190, 200),
        "hsv_spread": (10, 40, 30),
        "reagent": "o-Tolidine",
        "max_ppm": 50,
    },
    "NO2": {
        "name": "Nitrogen Dioxide",
        "formula": "NO₂",
        "color_name": "Pink/Red-Brown",
        "hsv_center": (5, 150, 150),
        "hsv_spread": (8, 45, 40),
        "reagent": "Griess reagent",
        "max_ppm": 100,
    },
}

GAS_LABELS = list(GAS_PROFILES.keys())
NUM_CLASSES = len(GAS_LABELS)

# Model hyper-parameters
RANDOM_STATE = 42
TEST_SPLIT = 0.2
RF_N_ESTIMATORS = 200
NN_HIDDEN_LAYERS = (128, 64, 32)
NN_MAX_ITER = 500

# Synthetic dataset size
SYNTHETIC_SAMPLES_PER_GAS = 500

# Image parameters
TUBE_IMG_WIDTH = 400
TUBE_IMG_HEIGHT = 80
