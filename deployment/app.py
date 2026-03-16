import streamlit as st
import tensorflow as tf
import numpy as np
import cv2

MODEL_PATH = "../checkpoints/fibrosis_classifier.keras"
IMG_SIZE = 224

# Load model
model = tf.keras.models.load_model(MODEL_PATH)

st.title("Pulmonary Fibrosis Detection")
st.write("Upload a Chest X-ray image to classify Fibrosis or Normal")

uploaded_file = st.file_uploader("Choose an X-ray image", type=["png","jpg","jpeg"])

if uploaded_file is not None:

    # Read image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    # Convert BGR → RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    st.image(img, caption="Uploaded Image", use_column_width=True)

    # -------------------------
    # Preprocessing
    # -------------------------
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # -------------------------
    # Prediction
    # -------------------------
    prediction = model.predict(img)[0][0]

    st.subheader("Prediction Result")

    # Assuming training labels
    # Fibrosis = 0
    # Normal = 1

    if prediction >= 0.5:
        result = "Normal Lung"
        confidence = prediction
        st.success(result)
    else:
        result = "Fibrosis Detected"
        confidence = 1 - prediction
        st.error(result)

    st.write(f"Confidence: {confidence*100:.2f}%")