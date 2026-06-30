import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image

# Setup page configuration
st.set_page_config(
    page_title="Military Object Detection System",
    page_icon="🛡️",
    layout="wide"
)

# Header
st.title("🛡️ Military Object Detection System")
st.markdown("### High-Precision Computer Vision for Defense Intelligence")
st.markdown("Upload a photo to detect targets. Adjust the confidence and IoU thresholds using the sidebar.")

# Sidebar controls
st.sidebar.header("⚙️ Inference Controls")

# Sliders for thresholds
conf_threshold = st.sidebar.slider("Confidence Threshold", min_value=0.01, max_value=1.00, value=0.25, step=0.01)
iou_threshold = st.sidebar.slider("IoU Threshold (NMS)", min_value=0.01, max_value=1.00, value=0.50, step=0.01)

st.sidebar.markdown("---")
st.sidebar.markdown("**Note:** If `models/best.pt` is not found, the system will use the default `yolov8n.pt` base model.")

# File uploader
uploaded_file = st.sidebar.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])

# Load model (caching to prevent reloading on every slider tweak)
@st.cache_resource
def load_model():
    import os
    if os.path.exists("models/best.pt"):
        return YOLO("models/best.pt")
    elif os.path.exists("models/last.pt"):
        return YOLO("models/last.pt")
    else:
        return YOLO("yolov8n.pt") # Base weights fallback

model = load_model()

if uploaded_file is not None:
    # Read the image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # Layout: two columns
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📸 Original Photo")
        st.image(img_rgb, use_column_width=True)

    with col2:
        st.subheader("🎯 Detection Result")
        
        # Run YOLO inference
        with st.spinner("Running Inference..."):
            # Ultralytics model predict
            results = model.predict(source=img_bgr, conf=conf_threshold, iou=iou_threshold)
            
            # Extract the rendered image with boxes
            res = results[0]
            rendered_bgr = res.plot()
            rendered_rgb = cv2.cvtColor(rendered_bgr, cv2.COLOR_BGR2RGB)
            
        st.image(rendered_rgb, use_column_width=True)
        
        # Display breakdown
        st.markdown(f"**Objects Detected:** {len(res.boxes)}")
        
        if len(res.boxes) > 0:
            with st.expander("View Detection Details"):
                for box in res.boxes:
                    class_id = int(box.cls[0].item())
                    class_name = model.names[class_id]
                    confidence = box.conf[0].item()
                    st.write(f"- **{class_name}** (Confidence: {confidence:.2f})")
else:
    st.info("👈 Please upload an image from the sidebar to begin.")
