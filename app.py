"""
AI-Based Diabetic Foot Ulcer Detection & Healing Monitoring System

Features:
- Ulcer / normal detection using the MobileNetV2-based model
- Grad-CAM explainability
- Clinical severity model with heuristic fallback
- Before/after healing monitoring
- Optional patient risk-factor context (sidebar questionnaire)
- Camera capture or file upload
- PDF report generation
- Custom visual styling

Run:
    streamlit run app.py

Required files (same folder):
    dfu_model_final.h5
    dfu_severity_clinical_model.h5   (optional)
    severity_analysis.py
    severity_clinical.py
    healing_tracker.py
    report_generator.py
"""

import os
import tempfile

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from severity_analysis import classify_severity_from_array
from severity_clinical import predict_clinical_severity
from healing_tracker import compare_healing, segment_wound
from report_generator import generate_report
from email_sender import send_report_email


IMG_SIZE = (224, 224)
MODEL_PATH = "dfu_model_final.h5"
CLINICAL_MODEL_PATH = "dfu_severity_clinical_model.h5"
LAST_CONV_LAYER_NAME = "out_relu"
CLASS_NAMES = ["normal", "ulcer"]


# -----------------------------
# Visual styling
# -----------------------------
def inject_custom_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@600;700&family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        .dfu-hero-title {
            font-family: 'Source Serif 4', serif;
            font-weight: 700;
            font-size: 2.3rem;
            color: #1F5F5B;
            margin-bottom: 0.15rem;
            line-height: 1.2;
        }

        .dfu-hero-sub {
            font-family: 'Inter', sans-serif;
            color: #5A655F;
            font-size: 0.98rem;
            margin-bottom: 0.5rem;
        }

        .dfu-section-label {
            font-family: 'Inter', sans-serif;
            font-weight: 700;
            letter-spacing: 0.03em;
            text-transform: uppercase;
            font-size: 0.78rem;
            color: #1F5F5B;
            margin-bottom: 0.4rem;
        }

        .dfu-badge {
            display: inline-block;
            padding: 0.28rem 0.85rem;
            border-radius: 999px;
            font-size: 0.88rem;
            font-weight: 600;
            color: white;
            margin-bottom: 0.4rem;
        }
        .badge-mild { background-color: #4C8A6A; }
        .badge-moderate { background-color: #D98E3D; }
        .badge-modsevere { background-color: #C2703A; }
        .badge-severe { background-color: #C75B4A; }
        .badge-normal { background-color: #3D6B8C; }

        .dfu-disclaimer {
            font-size: 0.8rem;
            color: #8A938D;
            border-top: 1px solid #DCE4DF;
            padding-top: 0.8rem;
            margin-top: 1.5rem;
        }

        .dfu-risk-note {
            background-color: #F1F5F2;
            border: 1px solid #DCE4DF;
            border-left: 5px solid #1F5F5B;
            border-radius: 8px;
            padding: 0.8rem 1.1rem;
            font-size: 0.9rem;
            color: #33403A;
        }

        div.stButton > button {
            background-color: #1F5F5B;
            color: white;
            border-radius: 6px;
            border: none;
            font-weight: 600;
        }
        div.stButton > button:hover {
            background-color: #164543;
            color: white;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def severity_badge_html(severity_text):
    """Builds a colour-coded HTML badge for a severity string."""
    text_lower = severity_text.lower()
    if "moderate-severe" in text_lower:
        css_class = "badge-modsevere"
    elif "severe" in text_lower:
        css_class = "badge-severe"
    elif "moderate" in text_lower:
        css_class = "badge-moderate"
    elif "mild" in text_lower:
        css_class = "badge-mild"
    else:
        css_class = "badge-normal"

    label = severity_text.split("(")[0].strip()
    return f'<span class="dfu-badge {css_class}">{label}</span>'


# -----------------------------
# Model loading
# -----------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_resource
def load_clinical_model():
    if not os.path.exists(CLINICAL_MODEL_PATH):
        return None
    return tf.keras.models.load_model(CLINICAL_MODEL_PATH)


# -----------------------------
# Image preprocessing
# -----------------------------
def preprocess_image(pil_image):
    img = pil_image.convert("RGB").resize(IMG_SIZE)
    img_array = np.array(img).astype("float32")
    img_batch = np.expand_dims(img_array, axis=0)
    return img_array, preprocess_input(img_batch.copy())


# -----------------------------
# Grad-CAM
# -----------------------------
def get_gradcam_heatmap(model, img_array_preprocessed, last_conv_layer_name):
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array_preprocessed)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy()


def overlay_heatmap_on_image(img_array, heatmap, alpha=0.4):
    heatmap_resized = cv2.resize(heatmap, (img_array.shape[1], img_array.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    superimposed = heatmap_color * alpha + img_array
    superimposed = np.uint8(np.clip(superimposed, 0, 255))
    return superimposed


# -----------------------------
# Severity
# -----------------------------
def show_severity_section(img_array):
    """Use the clinical model if available, otherwise the heuristic fallback."""
    clinical_model = load_clinical_model()

    if clinical_model is not None:
        img_batch = np.expand_dims(img_array, axis=0)
        img_preprocessed = preprocess_input(img_batch.copy())
        result = predict_clinical_severity(clinical_model, img_preprocessed)

        st.markdown('<div class="dfu-section-label">Severity (clinical model)</div>', unsafe_allow_html=True)
        st.markdown(severity_badge_html(result["severity"]), unsafe_allow_html=True)
        st.write(f"Predicted category: **{result['predicted_class']}**")

        st.caption("Class probabilities:")
        for cls, prob in result["probabilities"].items():
            st.write(f"- {cls}: {prob}%")

        st.caption(
            "This is an academic AI estimate. The DFUC2021 class-to-severity "
            "mapping is a project-level clinical synthesis and is not an "
            "official numeric staging scale."
        )
        return result

    image_bgr = cv2.cvtColor(img_array.astype("uint8"), cv2.COLOR_RGB2BGR)
    result = classify_severity_from_array(image_bgr)

    st.markdown('<div class="dfu-section-label">Severity (heuristic)</div>', unsafe_allow_html=True)
    st.markdown(severity_badge_html(result["severity"]), unsafe_allow_html=True)
    st.write(f"Wound area: {result['area_percent']}% of image")

    st.caption(
        "Clinical severity model not found. This result uses the "
        "HSV wound-area heuristic."
    )
    return result


# -----------------------------
# Risk questionnaire (sidebar)
# -----------------------------
def render_risk_sidebar():
    st.sidebar.header("Patient Risk Factors")
    st.sidebar.caption(
        "Optional context for your report. This does not affect the AI "
        "prediction — it is informational only."
    )

    diabetes_years = st.sidebar.slider("Years since diabetes diagnosis", 0, 40, 5)
    daily_check = st.sidebar.radio("Check feet daily?", ["Yes", "No"], horizontal=True)
    prev_ulcer = st.sidebar.radio("Previous foot ulcer history?", ["Yes", "No"], horizontal=True)
    neuropathy = st.sidebar.radio("Diagnosed peripheral neuropathy?", ["Yes", "No"], horizontal=True)
    smoker = st.sidebar.radio("Currently smokes?", ["Yes", "No"], horizontal=True)

    risk_factors = []
    if diabetes_years >= 10:
        risk_factors.append(f"Long-standing diabetes ({diabetes_years} years)")
    if daily_check == "No":
        risk_factors.append("Does not check feet daily")
    if prev_ulcer == "Yes":
        risk_factors.append("Previous foot ulcer history")
    if neuropathy == "Yes":
        risk_factors.append("Peripheral neuropathy diagnosed")
    if smoker == "Yes":
        risk_factors.append("Current smoker")

    return risk_factors


def render_risk_summary(risk_factors):
    st.markdown('<div class="dfu-section-label">Patient Context</div>', unsafe_allow_html=True)
    if risk_factors:
        items = "".join(f"<li>{factor}</li>" for factor in risk_factors)
        st.markdown(
            f'<div class="dfu-risk-note"><b>{len(risk_factors)} risk factor(s) noted:</b>'
            f'<ul>{items}</ul>'
            f'This is contextual information only and does not change the AI '
            f'prediction above.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="dfu-risk-note">No additional risk factors noted in the '
            'sidebar questionnaire.</div>',
            unsafe_allow_html=True,
        )


# -----------------------------
# Healing monitoring helpers
# -----------------------------
def save_uploaded_image(uploaded_file, prefix):
    suffix = os.path.splitext(uploaded_file.name)[1].lower()
    if suffix not in [".jpg", ".jpeg", ".png"]:
        suffix = ".jpg"

    fd, path = tempfile.mkstemp(prefix=prefix, suffix=suffix)
    os.close(fd)

    with open(path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    return path


def calculate_area_percent_from_image(image_bgr):
    mask, contour = segment_wound(image_bgr)
    total_area = image_bgr.shape[0] * image_bgr.shape[1]

    if total_area <= 0 or contour is None:
        return 0.0, mask, contour

    area_px = cv2.contourArea(contour)
    area_percent = (area_px / total_area) * 100.0
    return area_percent, mask, contour


def make_wound_overlay(image_bgr, contour):
    output = image_bgr.copy()
    if contour is not None:
        cv2.drawContours(output, [contour], -1, (0, 255, 0), 3)
    return cv2.cvtColor(output, cv2.COLOR_BGR2RGB)


def healing_monitoring_section():
    st.markdown('<div class="dfu-section-label">Healing Progress Monitoring</div>', unsafe_allow_html=True)
    st.write(
        "Upload two images of the same wound taken at different visits. "
        "The system compares the estimated wound area and reports the "
        "percentage change as an image-based monitoring indicator."
    )

    col1, col2 = st.columns(2)
    with col1:
        before_file = st.file_uploader(
            "Previous / Before image", type=["jpg", "jpeg", "png"], key="before_healing"
        )
    with col2:
        after_file = st.file_uploader(
            "Current / After image", type=["jpg", "jpeg", "png"], key="after_healing"
        )

    if before_file is None or after_file is None:
        st.info("Upload both Previous and Current wound images to calculate healing progress.")
        return

    before_pil = Image.open(before_file).convert("RGB")
    after_pil = Image.open(after_file).convert("RGB")

    before_bgr = cv2.cvtColor(np.array(before_pil), cv2.COLOR_RGB2BGR)
    after_bgr = cv2.cvtColor(np.array(after_pil), cv2.COLOR_RGB2BGR)

    before_area, before_mask, before_contour = calculate_area_percent_from_image(before_bgr)
    after_area, after_mask, after_contour = calculate_area_percent_from_image(after_bgr)

    before_path = save_uploaded_image(before_file, "dfu_before_")
    after_path = save_uploaded_image(after_file, "dfu_after_")

    try:
        result = compare_healing(before_path, after_path)
    finally:
        for path in [before_path, after_path]:
            try:
                os.remove(path)
            except OSError:
                pass

    before_vis = make_wound_overlay(before_bgr, before_contour)
    after_vis = make_wound_overlay(after_bgr, after_contour)

    st.subheader("Wound Area Comparison")
    img_col1, img_col2 = st.columns(2)
    with img_col1:
        st.image(before_vis, caption=f"Previous — estimated area: {before_area:.2f}%", use_container_width=True)
    with img_col2:
        st.image(after_vis, caption=f"Current — estimated area: {after_area:.2f}%", use_container_width=True)

    st.subheader("Healing Analysis")
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Previous Area", f"{before_area:.2f}%")
    with m2:
        st.metric("Current Area", f"{after_area:.2f}%")
    with m3:
        st.metric("Area Change", f"{result['area_change_pct']:.2f}%")

    status = result["healing_status"]
    if "Healing" in status:
        st.success(f"Status: {status}")
    elif "Worsening" in status:
        st.error(f"Status: {status}")
    else:
        st.warning(f"Status: {status}")

    st.bar_chart({"Previous": before_area, "Current": after_area})

    st.caption(
        "Note: Wound area is estimated using the project's HSV colour-thresholding "
        "and contour method. It is an academic monitoring indicator, not a "
        "clinically validated wound measurement."
    )


# -----------------------------
# PDF report
# -----------------------------
def generate_current_report(img_array, overlay, predicted_class, confidence, severity_result, risk_factors):
    temp_paths = []
    try:
        original_fd, original_path = tempfile.mkstemp(prefix="dfu_original_", suffix=".jpg")
        os.close(original_fd)
        temp_paths.append(original_path)

        gradcam_fd, gradcam_path = tempfile.mkstemp(prefix="dfu_gradcam_", suffix=".jpg")
        os.close(gradcam_fd)
        temp_paths.append(gradcam_path)

        Image.fromarray(img_array.astype("uint8")).save(original_path)
        Image.fromarray(overlay).save(gradcam_path)

        report_severity = None
        if severity_result is not None:
            report_severity = {
                "severity": severity_result["severity"],
                "area_percent": severity_result.get("area_percent"),
            }

        report_fd, report_path = tempfile.mkstemp(prefix="dfu_report_", suffix=".pdf")
        os.close(report_fd)
        temp_paths.append(report_path)

        generate_report(
            original_image_path=original_path,
            gradcam_image_path=gradcam_path,
            prediction_label=predicted_class,
            confidence=confidence,
            severity_result=report_severity,
            risk_factors=risk_factors,
            output_path=report_path,
        )

        with open(report_path, "rb") as f:
            pdf_bytes = f.read()
        return pdf_bytes

    finally:
        for path in temp_paths:
            try:
                os.remove(path)
            except OSError:
                pass


# -----------------------------
# Main application
# -----------------------------
def main():
    st.set_page_config(
        page_title="DFU AI Detection & Healing Monitoring",
        page_icon="\U0001FA76",
        layout="wide",
    )

    inject_custom_css()

    st.markdown('<div class="dfu-hero-title">AI-Based Diabetic Foot Ulcer Detection</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="dfu-hero-sub">Academic final-year project — AI-assisted ulcer detection, '
        'explainability, severity estimation, and healing monitoring.</div>',
        unsafe_allow_html=True,
    )

    risk_factors = render_risk_sidebar()

    tab1, tab2 = st.tabs(["Detection & Analysis", "Healing Monitoring"])

    # ==========================================
    # TAB 1: Detection
    # ==========================================
    with tab1:
        input_method = st.radio(
            "Image input method",
            ["Upload from device", "Take a photo now"],
            horizontal=True,
        )

        if input_method == "Upload from device":
            uploaded_file = st.file_uploader(
                "Upload a foot image", type=["jpg", "jpeg", "png"], key="main_foot_image"
            )
        else:
            uploaded_file = st.camera_input("Take a photo of the foot", key="main_foot_camera")

        if uploaded_file is None:
            st.info("Upload or capture a foot image to start AI-based analysis.")
        else:
            pil_image = Image.open(uploaded_file).convert("RGB")

            with st.container(border=True):
                st.markdown('<div class="dfu-section-label">Uploaded Image</div>', unsafe_allow_html=True)
                st.image(pil_image, caption="Input foot image", width=350)

            try:
                model = load_model()
            except Exception as e:
                st.error(f"Could not load the main DFU model. Check that '{MODEL_PATH}' exists and is valid.")
                st.exception(e)
                st.stop()

            img_array, img_preprocessed = preprocess_image(pil_image)

            prediction = float(model.predict(img_preprocessed, verbose=0)[0][0])
            predicted_class = CLASS_NAMES[1] if prediction > 0.5 else CLASS_NAMES[0]
            confidence = prediction if prediction > 0.5 else 1 - prediction

            with st.container(border=True):
                st.markdown('<div class="dfu-section-label">Prediction</div>', unsafe_allow_html=True)
                badge_class = "badge-severe" if predicted_class == "ulcer" else "badge-normal"
                st.markdown(
                    f'<span class="dfu-badge {badge_class}">{predicted_class.upper()}</span>',
                    unsafe_allow_html=True,
                )
                st.write(f"Confidence: **{confidence * 100:.2f}%**")
                st.progress(min(max(float(confidence), 0.0), 1.0))

            with st.container(border=True):
                st.markdown('<div class="dfu-section-label">Explainable AI — Grad-CAM</div>', unsafe_allow_html=True)
                try:
                    heatmap = get_gradcam_heatmap(model, img_preprocessed, LAST_CONV_LAYER_NAME)
                    overlay = overlay_heatmap_on_image(img_array, heatmap)
                    st.image(overlay, caption="Grad-CAM: model focus area", width=400)
                    st.caption("The heatmap shows image regions that contributed to the model's prediction.")
                except Exception as e:
                    overlay = img_array.astype("uint8")
                    st.warning(f"Grad-CAM could not be generated with the current model/layer configuration: {e}")

            severity_result = None
            if predicted_class == "ulcer":
                with st.container(border=True):
                    severity_result = show_severity_section(img_array)

            with st.container(border=True):
                render_risk_summary(risk_factors)

            with st.container(border=True):
                st.markdown('<div class="dfu-section-label">PDF Report</div>', unsafe_allow_html=True)

                if st.button("Generate PDF Report", key="generate_pdf"):
                    try:
                        pdf_bytes = generate_current_report(
                            img_array=img_array,
                            overlay=overlay,
                            predicted_class=predicted_class,
                            confidence=confidence,
                            severity_result=severity_result,
                            risk_factors=risk_factors,
                        )
                        st.session_state["last_pdf_bytes"] = pdf_bytes
                        st.session_state["last_prediction"] = predicted_class
                    except Exception as e:
                        st.error(f"Could not generate PDF report: {e}")

                if "last_pdf_bytes" in st.session_state:
                    st.download_button(
                        "Download Report (PDF)",
                        data=st.session_state["last_pdf_bytes"],
                        file_name="dfu_detection_report.pdf",
                        mime="application/pdf",
                        key="download_pdf",
                    )

                    st.markdown("---")
                    st.markdown(
                        '<div class="dfu-section-label">Send Report to Doctor</div>',
                        unsafe_allow_html=True,
                    )
                    doctor_email = st.text_input("Doctor's email address", key="doctor_email")

                    if st.button("Send Report to Doctor", key="send_email_btn"):
                        if not doctor_email or "@" not in doctor_email:
                            st.error("Please enter a valid email address.")
                        else:
                            sender_email = st.secrets.get("EMAIL_ADDRESS", None)
                            sender_password = st.secrets.get("EMAIL_PASSWORD", None)

                            if not sender_email or not sender_password:
                                st.error(
                                    "Email sending isn't configured yet. Add "
                                    "EMAIL_ADDRESS and EMAIL_PASSWORD to your "
                                    "Streamlit secrets (see README.md)."
                                )
                            else:
                                with st.spinner("Sending report..."):
                                    success, message = send_report_email(
                                        sender_email=sender_email,
                                        sender_password=sender_password,
                                        receiver_email=doctor_email,
                                        pdf_bytes=st.session_state["last_pdf_bytes"],
                                        prediction_label=st.session_state.get(
                                            "last_prediction", predicted_class
                                        ),
                                    )
                                if success:
                                    st.success(message)
                                else:
                                    st.error(message)

    # ==========================================
    # TAB 2: Healing monitoring
    # ==========================================
    with tab2:
        healing_monitoring_section()

    st.markdown(
        '<div class="dfu-disclaimer">Academic prototype only. This system is not a certified '
        'medical device and should not replace professional medical diagnosis or treatment '
        'decisions.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
