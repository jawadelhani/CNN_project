import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

IMG_SIZE = 160
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_plant_species_model.keras"
LABELS_PATH = BASE_DIR / "species_labels.json"

st.set_page_config(page_title="Plant Species Detector", page_icon="🌼")
st.title("Plant Species Classifier")
st.caption(
    "Classifies images into the five tf_flowers categories: "
    "daisy, dandelion, roses, sunflowers, and tulips."
)


@st.cache_resource
def load_assets():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}. Run train_species_lab.py first."
        )
    if not LABELS_PATH.exists():
        raise FileNotFoundError(
            f"Labels file not found: {LABELS_PATH}. Run train_species_lab.py first."
        )

    model = tf.keras.models.load_model(MODEL_PATH)
    with open(LABELS_PATH, "r", encoding="utf-8") as file:
        labels = json.load(file)

    if model.output_shape[-1] != len(labels):
        raise ValueError("The number of model outputs does not match the labels.")

    return model, labels


try:
    model, labels = load_assets()
except Exception as error:
    st.error(str(error))
    st.info("Train the model first by running: python train_species_lab.py")
    st.stop()

uploaded = st.file_uploader(
    "Upload a flower image",
    type=["jpg", "jpeg", "png"],
)

if uploaded is not None:
    try:
        image = Image.open(uploaded).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("The uploaded file is not a valid image.")
        st.stop()

    st.image(image, caption="Uploaded image", use_container_width=True)

    # Models perform their own rescaling internally, so pass RGB pixels in [0, 255].
    resized = image.resize((IMG_SIZE, IMG_SIZE))
    image_array = np.asarray(resized, dtype=np.float32)
    batch = np.expand_dims(image_array, axis=0)

    probabilities = model.predict(batch, verbose=0)[0]

    # TODO 7: Return the indices of the three highest probabilities.
    top3_indices = np.argsort(probabilities)[::-1][:3]

    best_index = int(top3_indices[0])
    best_confidence = float(probabilities[best_index])

    st.subheader(
        f"Top prediction: {labels[best_index].title()} "
        f"({best_confidence:.1%})"
    )

    if best_confidence < 0.60:
        st.warning(
            "Low confidence: the image may be blurry, off-angle, "
            "or outside the five trained flower species."
        )

    st.write("### Top-3 species probabilities")
    chart_data = {
        labels[int(index)].title(): float(probabilities[int(index)])
        for index in top3_indices
    }
    st.bar_chart(chart_data)
