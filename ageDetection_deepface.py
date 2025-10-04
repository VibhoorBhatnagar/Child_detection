import streamlit as st
import cv2
import tempfile
import numpy as np
import time

from deepface import DeepFace

# Cache the model wrapper to avoid reloading on every frame
@st.cache_resource
def load_deepface_model():
    # preload the model by running Once
    _ = DeepFace.build_model('Age')
    return _

def estimate_age_deepface(face_img, model):
    try:
        result = DeepFace.analyze(face_img, actions=['age'], 
                                 enforce_detection=False, models={'age': model},
                                 prog_bar=False)
        age = result['age']
        return int(age)
    except Exception as e:
        st.error(f"Age estimation error: {e}")
        return None

def detect_and_classify(frame, model):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    output = frame.copy()

    if len(faces) > 0:
        (x, y, w, h) = faces[0]
        face_img = frame[y:y+h, x:x+w]
        # Resize face_img for DeepFace to ~224x224
        face_img = cv2.resize(face_img, (224, 224))
        age = estimate_age_deepface(face_img, model)
        if age is not None:
            person_class = 'Child' if age < 15 else 'Adult'
            label = f"{person_class}, Age: {age}"
        else:
            label = "Age Estimation Failed"
        cv2.rectangle(output, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(output, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    else:
        label = "No face detected"
        cv2.putText(output, label, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    return output

def stream_video(video_source, stop_key, model):
    frame_placeholder = st.empty()
    cap = cv2.VideoCapture(video_source)
    while cap.isOpened() and not st.session_state.get(stop_key, False):
        ret, frame = cap.read()
        if not ret:
            break
        
        # Resize lower for faster processing
        frame = cv2.resize(frame, (320, 240))
        labeled_frame = detect_and_classify(frame, model)

        frame_placeholder.image(labeled_frame, channels="BGR", use_container_width=True)
        time.sleep(1/15)  # 15 FPS for smoothness
    cap.release()

def main():
    st.title("Optimized Realtime Child/Adult Age Estimation (DeepFace GPU)")

    st.sidebar.info("Ensure GPU-enabled TensorFlow is installed and configured correctly")

    mode = st.sidebar.radio("Input Type", ["RTSP", "Video File"])

    if "stop_rtsp" not in st.session_state:
        st.session_state.stop_rtsp = True
    if "stop_video" not in st.session_state:
        st.session_state.stop_video = True

    model = load_deepface_model()

    if mode == "RTSP":
        rtsp_url = st.text_input("RTSP URL")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Start RTSP", key="start_rtsp") and rtsp_url:
                st.session_state.stop_rtsp = False
                stream_video(rtsp_url, "stop_rtsp", model)
        with col2:
            if st.button("Stop RTSP", key="stop_rtsp_btn"):
                st.session_state.stop_rtsp = True

    else:
        uploaded_video = st.file_uploader("Upload Video", type=['mp4', 'avi', 'mov'])
        col1, col2 = st.columns(2)
        with col1:
            if uploaded_video and st.button("Start Video", key="start_video"):
                st.session_state.stop_video = False
                tfile = tempfile.NamedTemporaryFile(delete=False)
                tfile.write(uploaded_video.read())
                stream_video(tfile.name, "stop_video", model)
        with col2:
            if st.button("Stop Video", key="stop_video_btn"):
                st.session_state.stop_video = True

if __name__ == "__main__":
    main()
