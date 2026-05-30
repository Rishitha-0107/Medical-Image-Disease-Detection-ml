import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import gdown

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="AI Medical Image Disease Detection",
    page_icon="🩺",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main-title {
    text-align:center;
    color:#1565C0;
}

.stApp {
    background-color: #f8fafc;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# BASE DIRECTORY
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

# ==========================================
# GOOGLE DRIVE MODEL
# ==========================================

MODEL_ID = "1586PbLNlHZmn9-SMxYlxZhSaSijrW62j"

MODEL_PATH = os.path.join(
    BASE_DIR,
    "pneumonia_cnn_model.h5"
)

# ==========================================
# DOWNLOAD MODEL
# ==========================================

if not os.path.exists(MODEL_PATH):

    model_url = (
        f"https://drive.google.com/uc?id={MODEL_ID}"
    )

    with st.spinner(
        "Downloading AI CNN Model..."
    ):

        gdown.download(
            model_url,
            MODEL_PATH,
            quiet=False
        )

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    return tf.keras.models.load_model(
        MODEL_PATH
    )

model = load_model()

# ==========================================
# HEADER
# ==========================================

st.markdown(
    """
    <h1 class='main-title'>
    🩺 AI-Powered Medical Image Disease Detection
    </h1>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    ### Chest X-Ray Pneumonia Detection using CNN
    """
)

st.divider()

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title(
    "📤 Upload Chest X-Ray"
)

uploaded_file = st.sidebar.file_uploader(
    "Choose X-Ray Image",
    type=["jpg", "jpeg", "png"]
)

# ==========================================
# MAIN SECTION
# ==========================================

if uploaded_file is not None:

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    col1, col2 = st.columns(2)

    # ======================================
    # IMAGE DISPLAY
    # ======================================

    with col1:

        st.subheader(
            "🖼 Uploaded X-Ray"
        )

        st.image(
            image,
            use_container_width=True
        )

    # ======================================
    # IMAGE PREPROCESSING
    # ======================================

    resized_image = image.resize(
        (224, 224)
    )

    img_array = (
        np.array(resized_image)
        / 255.0
    )

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    # ======================================
    # PREDICTION
    # ======================================

    prediction = model.predict(
        img_array,
        verbose=0
    )[0][0]

    pneumonia_prob = (
        prediction * 100
    )

    normal_prob = (
        (1 - prediction) * 100
    )

    # ======================================
    # RESULTS
    # ======================================

    with col2:

        st.subheader(
            "🤖 AI Diagnosis Report"
        )

        if prediction > 0.5:

            st.error(
                "🚨 Pneumonia Detected"
            )

            st.metric(
                "Confidence Score",
                f"{pneumonia_prob:.2f}%"
            )

            st.progress(
                float(
                    pneumonia_prob / 100
                )
            )

            st.warning(
                """
                AI model indicates signs
                consistent with pneumonia.
                Please consult a medical professional.
                """
            )

        else:

            st.success(
                "✅ Normal Chest X-Ray"
            )

            st.metric(
                "Confidence Score",
                f"{normal_prob:.2f}%"
            )

            st.progress(
                float(
                    normal_prob / 100
                )
            )

            st.info(
                """
                No significant pneumonia
                patterns detected by AI.
                """
            )

# ==========================================
# DEFAULT SCREEN
# ==========================================

else:

    st.info(
        """
        Upload a Chest X-Ray image
        to start AI-powered analysis.
        """
    )

# ==========================================
# FEATURES
# ==========================================

st.divider()

st.subheader(
    "🏥 AI System Features"
)

c1, c2, c3 = st.columns(3)

with c1:

    st.success(
        "✔ CNN-Based Disease Detection"
    )

with c2:

    st.success(
        "✔ Instant Image Analysis"
    )

with c3:

    st.success(
        "✔ Confidence Score Prediction"
    )

# ==========================================
# DISCLAIMER
# ==========================================

st.warning(
    """
    This system is developed for educational
    and research purposes only.

    It should not replace professional
    medical diagnosis.
    """
)

# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.caption(
    """
    AI-Powered Medical Image Disease Detection
    | Deep Learning CNN Model
    """
)
