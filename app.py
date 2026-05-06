"""
Gas Tube Detector — Streamlit Web Application

Upload a gas tube image and get AI-powered predictions for:
  - Gas type identification
  - Concentration estimation (ppm)
  - Danger level assessment
"""

import os
import sys
import cv2
import numpy as np
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import GAS_PROFILES, GAS_LABELS, MODEL_DIR, STATIC_DIR
from src.color_extractor import extract_color_features
from src.model import GasTubePredictor
from src.predict import predict_from_array
from src.dataset_generator import generate_tube_image
from src.visualize import plot_gas_color_map, plot_detection_limits

st.set_page_config(
    page_title="Gas Tube Detector",
    page_icon="🧪",
    layout="wide",
)


@st.cache_resource
def load_predictor():
    """Load trained models (cached)."""
    return GasTubePredictor.load(MODEL_DIR)


def main():
    st.title("Gas Tube Detector — AI Color Model Prediction")
    st.markdown(
        """
        **Colorimetric gas detection** powered by machine learning.
        Upload an image of a reacted gas tube, and the AI model will identify
        the gas type and estimate its concentration based on color analysis.

        ---
        *Project BTP2CSE160 — School of Computer Science and Engineering*
        """
    )

    # Sidebar
    st.sidebar.header("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Predict from Image", "Interactive Simulator", "Gas Reference", "About"],
    )

    if page == "Predict from Image":
        page_predict()
    elif page == "Interactive Simulator":
        page_simulator()
    elif page == "Gas Reference":
        page_reference()
    elif page == "About":
        page_about()


def page_predict():
    st.header("Upload Gas Tube Image")

    uploaded_file = st.file_uploader(
        "Upload a gas tube image (PNG, JPG)",
        type=["png", "jpg", "jpeg", "bmp"],
    )

    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if image is None:
            st.error("Could not read the image. Please upload a valid image file.")
            return

        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("Uploaded Image")
            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)

        with col2:
            st.subheader("Color Analysis")
            features = extract_color_features(image)

            # Display key features
            feat_col1, feat_col2, feat_col3 = st.columns(3)
            feat_col1.metric("Mean Hue", f"{features['mean_h']:.1f}")
            feat_col2.metric("Mean Saturation", f"{features['mean_s']:.1f}")
            feat_col3.metric("Mean Value", f"{features['mean_v']:.1f}")

            feat_col1.metric("Dominant Hue", features["dominant_h"])
            feat_col2.metric("Dominant Sat", features["dominant_s"])
            feat_col3.metric("Dominant Val", features["dominant_v"])

            st.metric("Reacted Length", f"{features['reacted_length_frac'] * 100:.1f}%")

        # Prediction
        st.markdown("---")
        st.subheader("AI Prediction")

        try:
            predictor = load_predictor()
            result = predictor.predict(features)

            res_col1, res_col2, res_col3, res_col4 = st.columns(4)

            res_col1.metric("Gas Detected", f"{result['formula']}")
            res_col2.metric("Concentration", f"{result['concentration_ppm']:.1f} ppm")
            res_col3.metric("Confidence", f"{result['confidence'] * 100:.1f}%")

            danger_colors = {
                "Low": "green",
                "Moderate": "orange",
                "High": "red",
                "Critical": "red",
            }
            danger_color = danger_colors.get(result["danger_level"], "gray")
            res_col4.markdown(
                f"**Danger Level**<br>"
                f"<span style='color:{danger_color}; font-size:1.5em; font-weight:bold'>"
                f"{result['danger_level']}</span>",
                unsafe_allow_html=True,
            )

            # Detailed result table
            with st.expander("Detailed Results"):
                st.json(
                    {
                        "Gas Type": result["gas_type"],
                        "Gas Name": result["gas_name"],
                        "Formula": result["formula"],
                        "Confidence": f"{result['confidence'] * 100:.2f}%",
                        "Concentration (ppm)": result["concentration_ppm"],
                        "Max Safe PPM": result["max_ppm"],
                        "Danger Level": result["danger_level"],
                        "Reagent": result["reagent"],
                        "Color Reaction": result["color_name"],
                    }
                )

        except FileNotFoundError:
            st.warning(
                "Models not trained yet. Please run the training pipeline first:\n\n"
                "```bash\npython src/train.py\n```"
            )


def page_simulator():
    st.header("Interactive Gas Tube Simulator")
    st.markdown("Simulate a gas tube reaction and see the AI prediction in real-time.")

    col1, col2 = st.columns([1, 2])

    with col1:
        gas_type = st.selectbox(
            "Select Gas Type",
            GAS_LABELS,
            format_func=lambda x: f"{GAS_PROFILES[x]['formula']} — {GAS_PROFILES[x]['name']}",
        )

        concentration = st.slider(
            "Concentration (%)",
            min_value=5,
            max_value=100,
            value=50,
            step=5,
            help="Percentage of maximum detectable concentration",
        )

        noise = st.slider(
            "Noise Level",
            min_value=0.0,
            max_value=0.3,
            value=0.05,
            step=0.01,
            help="Simulated measurement noise",
        )

    conc_frac = concentration / 100.0
    rng = np.random.default_rng(42)
    tube_img = generate_tube_image(gas_type, conc_frac, noise_level=noise, rng=rng)

    with col2:
        st.subheader("Simulated Tube Image")
        st.image(cv2.cvtColor(tube_img, cv2.COLOR_BGR2RGB), use_container_width=True)

        profile = GAS_PROFILES[gas_type]
        actual_ppm = conc_frac * profile["max_ppm"]
        st.info(
            f"**Ground Truth:** {profile['formula']} at {actual_ppm:.1f} ppm "
            f"({concentration}% of max {profile['max_ppm']} ppm)"
        )

    # Predict
    st.markdown("---")
    st.subheader("AI Prediction on Simulated Tube")

    try:
        predictor = load_predictor()
        features = extract_color_features(tube_img)
        result = predictor.predict(features)

        pred_col1, pred_col2, pred_col3, pred_col4 = st.columns(4)
        pred_col1.metric("Predicted Gas", result["formula"])
        pred_col2.metric("Predicted PPM", f"{result['concentration_ppm']:.1f}")
        pred_col3.metric("Confidence", f"{result['confidence'] * 100:.1f}%")

        is_correct = result["gas_type"] == gas_type
        pred_col4.metric(
            "Classification",
            "Correct" if is_correct else "Incorrect",
        )

        error_ppm = abs(result["concentration_ppm"] - actual_ppm)
        st.metric("Concentration Error", f"{error_ppm:.2f} ppm")

    except FileNotFoundError:
        st.warning("Models not trained yet. Run `python src/train.py` first.")


def page_reference():
    st.header("Gas Reference Guide")
    st.markdown("Characteristic color reactions for each detectable gas type.")

    # Color map
    color_map_path = os.path.join(STATIC_DIR, "gas_color_map.png")
    if not os.path.exists(color_map_path):
        color_map_path = plot_gas_color_map()
    st.image(color_map_path, use_container_width=True)

    # Gas details table
    st.markdown("---")
    st.subheader("Detectable Gases")

    for gas_key in GAS_LABELS:
        profile = GAS_PROFILES[gas_key]
        with st.expander(f"{profile['formula']} — {profile['name']}"):
            col1, col2 = st.columns([1, 2])
            with col1:
                h, s, v = profile["hsv_center"]
                color_swatch = np.full((60, 120, 3), [h, s, v], dtype=np.uint8)
                color_rgb = cv2.cvtColor(color_swatch, cv2.COLOR_HSV2RGB)
                st.image(color_rgb, caption="Reaction Color", width=120)
            with col2:
                st.markdown(
                    f"- **Reagent:** {profile['reagent']}\n"
                    f"- **Color Change:** {profile['color_name']}\n"
                    f"- **Max Detection:** {profile['max_ppm']} ppm\n"
                    f"- **HSV Center:** H={h}, S={s}, V={v}"
                )

    # Detection limits chart
    st.markdown("---")
    st.subheader("Detection Limits vs. Sample Volume")
    det_path = os.path.join(STATIC_DIR, "detection_limits.png")
    if not os.path.exists(det_path):
        det_path = plot_detection_limits()
    st.image(det_path, use_container_width=True)


def page_about():
    st.header("About This Project")
    st.markdown(
        """
        ### Gas Tube Detector — AI Color Model Prediction
        **Project ID:** BTP2CSE160  
        **Department:** School of Computer Science and Engineering  
        **Program:** B.Tech (CSE) — 4th Semester

        ---

        ### Team Members
        | Name | Roll Number |
        |------|-------------|
        | Shahil Kumar | 2410030442 |
        | Garvit | 2410030472 |
        | Devanshi Jain | 2410030209 |
        | Aryan Paul | 2410030340 |

        ---

        ### How It Works

        1. **Colorimetric Reaction:** A target gas is drawn through a sealed glass
           tube containing a granular reagent. The reagent changes color proportional
           to the gas concentration.

        2. **Color Feature Extraction:** The AI system analyzes the tube image using
           HSV and RGB color spaces, extracting statistical features like mean, 
           standard deviation, dominant colors, and spatial gradients.

        3. **Machine Learning Prediction:** An ensemble of Random Forest and Neural
           Network classifiers identifies the gas type, while a Gradient Boosting
           regressor estimates the concentration in ppm.

        4. **Danger Assessment:** The system compares the detected concentration
           against known safety thresholds to provide a danger level rating.

        ---

        ### Technical Stack
        - **Python 3.10+**
        - **OpenCV** — Image processing & color analysis
        - **scikit-learn** — ML models (Random Forest, MLP, Gradient Boosting)
        - **Streamlit** — Interactive web interface
        - **NumPy / Pandas** — Data processing
        - **Matplotlib** — Visualization

        ---

        ### Architecture
        ```
        Image Input → Color Feature Extraction (HSV/RGB)
                         ↓
              Gas Type Classifier (RF + MLP Ensemble)
                         ↓
           Concentration Regressor (Gradient Boosting)
                         ↓
              Danger Level Assessment → Output
        ```
        """
    )


if __name__ == "__main__":
    main()
