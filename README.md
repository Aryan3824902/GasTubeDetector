# Gas Tube Detector — AI Color Model Prediction

**Project ID:** BTP2CSE160  
**Department:** School of Computer Science and Engineering  
**Program:** B.Tech (CSE) — 4th Semester

## Team Members

| Name | Roll Number |
|------|-------------|
| Shahil Kumar | 2410030442 |
| Garvit | 2410030472 |
| Devanshi Jain | 2410030209 |
| Aryan Paul | 2410030340 |

---

## Overview

An AI-powered colorimetric gas tube detection system that uses machine learning to identify gas types and estimate concentrations from images of reacted reagent tubes.

The system analyzes the **color change** in a gas tube after exposure to a target gas. Using HSV/RGB color space analysis, it extracts features from the tube image and feeds them into an ensemble ML model for:

1. **Gas Type Classification** — Identifies which gas caused the reaction (H₂S, SO₂, CO, NH₃, Cl₂, NO₂)
2. **Concentration Estimation** — Predicts the gas concentration in ppm
3. **Danger Level Assessment** — Categorizes the reading as Low / Moderate / High / Critical

## Architecture

```
Image Input → Color Feature Extraction (HSV/RGB)
                 ↓
      Gas Type Classifier (Random Forest + MLP Ensemble)
                 ↓
       Concentration Regressor (Gradient Boosting)
                 ↓
          Danger Level Assessment → Output
```

## Detectable Gases

| Gas | Formula | Color Reaction | Reagent | Max Detection |
|-----|---------|---------------|---------|---------------|
| Hydrogen Sulfide | H₂S | Black/Dark Brown | Lead acetate | 100 ppm |
| Sulfur Dioxide | SO₂ | Blue/Purple | Iodine starch | 200 ppm |
| Carbon Monoxide | CO | Brown/Dark Brown | Palladium chloride | 500 ppm |
| Ammonia | NH₃ | Yellow-Green | Bromophenol blue | 300 ppm |
| Chlorine | Cl₂ | Yellow-Orange | o-Tolidine | 50 ppm |
| Nitrogen Dioxide | NO₂ | Pink/Red-Brown | Griess reagent | 100 ppm |

## Setup & Installation

```bash
# Clone the repository
git clone https://github.com/Aryan3824902/GasTubeDetector.git
cd GasTubeDetector

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Train the Model

```bash
python src/train.py
```

This will:
- Generate 3,000 synthetic gas tube images (500 per gas type)
- Train the gas type classifier (Random Forest + MLP ensemble)
- Train the concentration regressor (Gradient Boosting)
- Save models to `models/`
- Output training metrics

### 2. Run the Web App

```bash
streamlit run app.py
```

Features:
- **Upload Image** — Upload a gas tube image for AI prediction
- **Interactive Simulator** — Simulate gas tubes with adjustable parameters
- **Gas Reference** — View all detectable gases and their color profiles

### 3. Command-Line Prediction

```bash
python src/predict.py path/to/tube_image.png
```

### 4. Run Tests

```bash
pytest tests/ -v
```

## Project Structure

```
GasTubeDetector/
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── config.py                  # Configuration & gas profiles
├── app.py                     # Streamlit web application
├── src/
│   ├── __init__.py
│   ├── dataset_generator.py   # Synthetic dataset generation
│   ├── color_extractor.py     # Color feature extraction (HSV/RGB)
│   ├── model.py               # ML models (classifier + regressor)
│   ├── train.py               # Training pipeline
│   ├── predict.py             # Prediction interface
│   └── visualize.py           # Visualization utilities
├── tests/
│   └── test_pipeline.py       # Unit tests
├── data/
│   └── synthetic/             # Generated training data
├── models/                    # Saved trained models
└── static/                    # Generated charts and images
```

## How It Works

### Colorimetric Detection Principle

A gas tube detector works by drawing an air sample through a sealed glass tube containing a granular reagent. When the target gas contacts the reagent, a visible color change occurs. The **length and intensity** of the color change are proportional to the gas concentration.

### AI Color Model

1. **Feature Extraction:** The system converts the tube image to HSV color space and extracts:
   - Mean, standard deviation, median, skewness, kurtosis of H/S/V channels
   - Dominant colors via histogram analysis
   - RGB channel ratios
   - Spatial color gradient along tube length
   - Estimated reacted region length

2. **Classification:** An ensemble of Random Forest (200 trees) and MLP Neural Network (128-64-32 architecture) classifies the gas type with probability averaging.

3. **Regression:** A Gradient Boosting Regressor (200 estimators) predicts the exact concentration in ppm, using color features plus the classified gas type.

## Detection Limits

| Method | Sample Volume | LOD |
|--------|--------------|-----|
| Hand Pump | 100 mL | 10 ppm |
| 1L Electric Pump | 1 L | ~1 ppm |
| 10L Electric Pump | 10 L | ~10 ppb |
| Large Volume | 100 L | ~2 ppb |

## License

This project is developed for academic purposes as part of the B.Tech CSE program.
