import streamlit as st
import cv2
from ultralytics import YOLO
import threading
import os
import time

# Load pre-trained YOLOv11 model (auto-downloads if not present)
@st.cache_resource
def load_model():
    model_path = "E:\Office_project\People_detection\model\yolo11n.pt"  # Alternatives: yolov11s.pt, yolov11m.pt, etc.
    if not os.path.exists(model_path):
        st.sidebar.info(f"Downloading pre-trained model: {model_path}")
    try:
        model = YOLO(model_path)
        st.sidebar.success("Pre-trained YOLOv11 model loaded successfully!")
        return model
    except Exception as e:
        st.error(f"Failed to load model: {str(e)}. Ensure internet access for auto-download.")
        return None

# Display tracker options
def display_tracker_options():
    display_tracker = st.sidebar.radio("Display Tracker", ('Yes', 'No'))
    is_display_tracker = display_tracker == 'Yes'
    if is_display_tracker:
        tracker_type = st.sidebar.radio("Tracker", ("bytetrack.yaml", "botsort.yaml"))
        return is_display_tracker, tracker_type
    return is_display_tracker, None

# Process and display frames for a single RTSP stream
def process_rtsp_stream(rtsp_url, conf, model, is_display_tracker, tracker, st_frame, stop_event):
    if not model:
        st_frame.error("Model not loaded. Check console for errors.")
        return
    
    vid_cap = cv2.VideoCapture(rtsp_url)
    if not vid_cap.isOpened():
        st_frame.error(f"Failed to open RTSP stream: {rtsp_url}. Verify URL and network.")
        return
    
    vid_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffering for real-time
    while not stop_event.is_set() and vid_cap.isOpened():
        success, image = vid_cap.read()
        if success:
            image = cv2.resize(image, (720, int(720 * (9 / 16))))
            if is_display_tracker:
                res = model.track(image, conf=conf, persist=True, tracker=tracker, classes=[0])  # Class 0: 'person'
            else:
                res = model.predict(image, conf=conf, classes=[0])
            res_plotted = res[0].plot()
            st_frame.image(res_plotted, caption='Detected Video', channels="BGR", use_column_width=True)
        else:
            st_frame.warning("Stream interrupted. Reconnecting...")
            vid_cap.release()
            vid_cap = cv2.VideoCapture(rtsp_url)
        time.sleep(0.03)  # Control FPS to avoid overload
    vid_cap.release()

# Main app
def main():
    st.title("Multi-Camera Person Detection and Tracking (Using Pre-Trained YOLOv11)")

    model = load_model()
    if not model:
        return

    rtsp_inputs = st.sidebar.text_input( "rtsp://admin:Admin@123@192.168.1.2:554/stream1", "rtsp://admin:Admin@123@192.168.1.9:554/stream2")
    rtsp_urls = [url.strip() for url in rtsp_inputs.split(",") if url.strip()]

    conf = st.sidebar.slider("Confidence Threshold", min_value=0.0, max_value=1.0, value=0.5, step=0.01)
    is_display_tracker, tracker = display_tracker_options()

    if st.sidebar.button("Start Detection"):
        if not rtsp_urls:
            st.sidebar.error("Please enter at least one RTSP URL.")
            return

        tab_names = [f"Camera {i+1}" for i in range(len(rtsp_urls))]
        tabs = st.tabs(tab_names)

        threads = []
        stop_events = []
        st_frames = []

        for i, (tab, rtsp_url) in enumerate(zip(tabs, rtsp_urls)):
            with tab:
                st.header(f"Feed: {rtsp_url}")
                st_frame = st.empty()
                st_frames.append(st_frame)
                stop_event = threading.Event()
                stop_events.append(stop_event)
                thread = threading.Thread(target=process_rtsp_stream, args=(rtsp_url, conf, model, is_display_tracker, tracker, st_frame, stop_event))
                thread.daemon = True
                threads.append(thread)
                thread.start()

        # Stop button
        if st.sidebar.button("Stop Detection"):
            for stop_event in stop_events:
                stop_event.set()
            for thread in threads:
                thread.join(timeout=1.0)
            st.sidebar.success("Detection stopped.")

if __name__ == "__main__":
    main()