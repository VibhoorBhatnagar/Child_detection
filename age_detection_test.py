import streamlit as st
import cv2
import tempfile
import numpy as np
import time

def dummy_estimate_age(face_img):
    mean_brightness = np.mean(face_img)
    if mean_brightness > 120:
        return 10
    return 30

def detect_and_classify(frame, child_height_threshold=160):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    output = frame.copy()

    if len(faces) > 0:
        for (x, y, w, h) in faces:
            face_img = frame[y:y+h, x:x+w]
            age = dummy_estimate_age(face_img)
            person_class = 'Child' if age < 15 else 'Adult'
            label = f"{person_class}, Age: {age}"
            cv2.rectangle(output, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(output, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            break
    else:
        person_height = int(frame.shape[0] * 0.5)
        person_class = 'Child' if person_height < child_height_threshold else 'Adult'
        label = f"Fallback: {person_class}"
        cv2.putText(output, label, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    return output

def stream_video(video_source, stop_key):
    frame_placeholder = st.empty()
    cap = cv2.VideoCapture(video_source)
    while cap.isOpened() and not st.session_state.get(stop_key, False):
        ret, frame = cap.read()
        if not ret:
            break
        
        # Resize frame for smoother streaming
        frame = cv2.resize(frame, (640, 480))
        labeled_frame = detect_and_classify(frame)

        # Use updated parameter for width
        frame_placeholder.image(labeled_frame, channels="BGR", use_container_width=True)

        time.sleep(1/30)  # ~30 FPS
    cap.release()

def main():
    st.title("Realtime Child/Adult Classification Demo")
    mode = st.sidebar.radio("Input Type", ["RTSP", "Video File"])

    if "stop_rtsp" not in st.session_state:
        st.session_state.stop_rtsp = True
    if "stop_video" not in st.session_state:
        st.session_state.stop_video = True

    if mode == "RTSP":
        rtsp_url = st.text_input("RTSP URL")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Start RTSP", key="start_rtsp") and rtsp_url:
                st.session_state.stop_rtsp = False
                stream_video(rtsp_url, "stop_rtsp")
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
                stream_video(tfile.name, "stop_video")
        with col2:
            if st.button("Stop Video", key="stop_video_btn"):
                st.session_state.stop_video = True

if __name__ == "__main__":
    main()
