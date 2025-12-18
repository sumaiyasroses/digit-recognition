import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from streamlit_drawable_canvas import st_canvas

# ---------- Page Config ----------
st.set_page_config(
    page_title="Digit Recognition",
    page_icon="✍️",
    layout="centered"
)

# ---------- Custom Styling ----------
st.markdown("""
<style>
.title {
    text-align: center;
    font-size: 40px;
    font-weight: 700;
}
.subtitle {
    text-align: center;
    color: gray;
    margin-bottom: 20px;
}
.result {
    font-size: 28px;
    font-weight: bold;
    color: #4CAF50;
}
</style>
""", unsafe_allow_html=True)

# ---------- Title ----------
st.markdown("<div class='title'>✍️ Handwritten Digit Recognition</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Draw a single digit (0–9) and let AI predict it</div>", unsafe_allow_html=True)

st.divider()


model = load_model("digit_model.h5")
col1, col2 = st.columns([1.2, 1])

with col1:
    st.markdown("### 🎨 Draw Here")
    canvas = st_canvas(
        fill_color="black",
        stroke_width=15,
        stroke_color="white",
        background_color="black",
        width=280,
        height=280,
        drawing_mode="freedraw",
        key="canvas",
    )

with col2:
    st.markdown("### 📌 Instructions")
    st.write("• Draw **one digit only**")
    st.write("• Keep it **centered**")
    st.write("• Use **clear strokes**")
    st.write("• Avoid touching borders")

st.divider()

# ---------- Prediction ----------
if st.button("🔮 Predict Digit"):
    if canvas.image_data is not None:

        img = canvas.image_data
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img, (28, 28))
        img = img / 255.0
        img = img.reshape(1, 28, 28, 1)

        prediction = model.predict(img)
        digit = np.argmax(prediction)
        confidence = np.max(prediction) * 100

        st.markdown(f"<div class='result'>Predicted Digit: {digit}</div>", unsafe_allow_html=True)
        st.write(f"Confidence: **{confidence:.2f}%**")

        st.markdown("### 📊 Prediction Probabilities")
        st.bar_chart(prediction[0])

        st.markdown("### 🖼️ Processed Image (28×28)")
        st.image(img.reshape(28, 28), width=120)

    else:
        st.warning("Please draw a digit before predicting.")

# ---------- Footer ----------
st.divider()
st.caption("Built with CNN • TensorFlow • Streamlit")
