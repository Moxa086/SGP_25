
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

# Load trained deepfake detection model
model = tf.keras.models.load_model("deepfake_detector.h5")

# Image preprocessing function
def preprocess_image(image):
    image = np.array(image)
    image = cv2.resize(image, (224, 224))  # Resize to match model input
    image = image / 255.0  # Normalize
    image = np.expand_dims(image, axis=0)  # Add batch dimension
    return image

# Streamlit UI
st.title("Deepfake Image Detector")
st.write("Upload an image to check if it's **Real or Fake**.")

# Upload image
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess and predict
    processed_image = preprocess_image(image)
    prediction = model.predict(processed_image)[0][0]

    # Display results
    if prediction > 0.5:
        st.error("⚠️ **Deepfake Detected!** (Fake Image)")
    else:
        st.success("✅ **This is a Real Image!**")

    st.write(f"Confidence Score: {prediction:.4f}")
