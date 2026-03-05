'''import streamlit as st
import numpy as np
from PIL import Image, ImageEnhance
from streamlit_cropper import st_cropper
import tensorflow as tf

# ------------------------------
# Page config
# ------------------------------
st.set_page_config(page_title="Skin Analysis", layout="centered")
st.title("Skin Image Analysis")

# ------------------------------
# Load trained model
# ------------------------------


@st.cache_resource
def load_model():
    return tf.keras.models.load_model("best_model.h5")

model = load_model()

# ------------------------------
# File uploader
# ------------------------------
uploaded_file = st.file_uploader(
    "📤 Upload a clear skin image",
    type=["jpg", "jpeg", "png"]
)

# ------------------------------
# Prediction function
# ------------------------------
def predict_skin(image_array):
    image_array = np.expand_dims(image_array, axis=0)  # (1, 224, 224, 3)
    prediction = model.predict(image_array)[0][0]
    if 0.4<prediction<0.6:
        label = "Not an image of skin, re-check again!"
    elif prediction>0.5:
        label= "Diseased!"
    else:
        label="Healthy"
    confidence = float(prediction) if prediction > 0.5 else float(1 - prediction)

    return label, confidence


# ------------------------------
# Main logic
# ------------------------------
if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    # -------- CROP --------
    st.subheader("Crop Image")

    cropped_img = st_cropper(
        image,
        realtime_update=True,
        box_color="#00C4A7",
        aspect_ratio=None,
        return_type="image"
    )

    st.divider()

    # -------- EDIT --------
    st.subheader("Edit Image")

    col1, col2, col3 = st.columns(3)

    with col1:
        rotate_angle = st.slider("🔄 Rotate", -180, 180, 0)

    with col2:
        brightness = st.slider("☀️ Brightness", 0.5, 2.0, 1.0)

    with col3:
        contrast = st.slider("🎚️ Contrast", 0.5, 2.0, 1.0)

    # -------- APPLY EDITS --------
    edited_img = cropped_img.rotate(rotate_angle, expand=True)
    edited_img = ImageEnhance.Brightness(edited_img).enhance(brightness)
    edited_img = ImageEnhance.Contrast(edited_img).enhance(contrast)

    st.divider()

    # -------- FINAL --------
    st.subheader("Final Image for Analysis")

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.image(edited_img, width=300)

    # -------- ANALYSIS --------
    if st.button("🧠 Analyze Skin", use_container_width=True):
        img = edited_img.resize((224, 224))
        img_arr = np.array(img) / 255.0

        label, confidence = predict_skin(img_arr)

        st.success(f"🩺 Prediction: **{label}**")
        st.progress(confidence)
        #st.write(f"📊 Confidence: **{confidence:.2f}**")

        #st.info("Result generated using your trained CNN model.")
'''


import streamlit as st
import numpy as np
from PIL import Image, ImageEnhance
from streamlit_cropper import st_cropper
import tensorflow as tf
import cv2

IMG_SIZE = 224

# ------------------------------
# Page config
# ------------------------------
st.set_page_config(page_title="Skin Analysis", layout="centered")
st.title("🧴 Skin Image Analysis")

# ------------------------------
# Load trained model
# ------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("best_model.h5", compile=False)

model = load_model()

# ------------------------------
# Skin detection (YCrCb)
# ------------------------------
def is_skin_image_pil(pil_img, threshold=0.45):
    img = np.array(pil_img)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, (0, 135, 85), (255, 180, 135))

    skin_pixels = np.sum(mask > 0)
    total_pixels = img.shape[0] * img.shape[1]
    skin_ratio = skin_pixels / total_pixels

    return skin_ratio > threshold, skin_ratio

# ------------------------------
# Prediction function
# ------------------------------
def predict_skin(image_array):
    image_array = np.expand_dims(image_array, axis=0)
    prob = float(model.predict(image_array)[0][0])

    # Low confidence zone
    if 0.4 < prob < 0.6:
        return "⚠️ Low confidence — may not be a valid skin image", prob

    if prob > 0.5:
        return "🟥 Diseased", prob
    else:
        return "🟩 Healthy", 1 - prob


# ------------------------------
# File uploader
# ------------------------------
uploaded_file = st.file_uploader(
    "📤 Upload a clear skin image",
    type=["jpg", "jpeg", "png"]
)

# ------------------------------
# Main logic
# ------------------------------
if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    # -------- CROP --------
    st.subheader("✂️ Crop Image")

    cropped_img = st_cropper(
        image,
        realtime_update=True,
        box_color="#00C4A7",
        aspect_ratio=None,
        return_type="image"
    )

    st.divider()

    # -------- EDIT --------
    st.subheader("🎛️ Edit Image")

    col1, col2, col3 = st.columns(3)

    with col1:
        rotate_angle = st.slider("🔄 Rotate", -180, 180, 0)

    with col2:
        brightness = st.slider("☀️ Brightness", 0.5, 2.0, 1.0)

    with col3:
        contrast = st.slider("🎚️ Contrast", 0.5, 2.0, 1.0)

    # -------- APPLY EDITS --------
    edited_img = cropped_img.rotate(rotate_angle, expand=True)
    edited_img = ImageEnhance.Brightness(edited_img).enhance(brightness)
    edited_img = ImageEnhance.Contrast(edited_img).enhance(contrast)

    st.divider()

    # -------- FINAL PREVIEW --------
    st.subheader("🖼️ Final Image for Analysis")

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.image(edited_img, width=300)

    # -------- ANALYSIS --------
    if st.button("🧠 Analyze Skin", use_container_width=True):

        # ---- Skin detection first ----
        is_skin, skin_ratio = is_skin_image_pil(edited_img)

        #st.info(f"🔍 Skin pixel ratio: **{skin_ratio:.2f}**")

        if not is_skin:
            st.error("❌ This does NOT appear to be a skin image.\n\nPlease upload a proper skin photo.")
        else:
            # ---- Prepare for model ----
            img = edited_img.resize((IMG_SIZE, IMG_SIZE))
            img_arr = np.array(img) / 255.0

            label, confidence = predict_skin(img_arr)

            # ---- Display result ----
            if "Low confidence" in label:
                st.warning(label)
            elif "Diseased" in label:
                st.error(f"🩺 Prediction: **{label}**")
            else:
                st.success(f"🩺 Prediction: **{label}**")

            st.progress(confidence)
            st.write(f"📊 Confidence: **{confidence:.2f}**")

            st.caption("Result generated using trained CNN + skin detection filter.")
