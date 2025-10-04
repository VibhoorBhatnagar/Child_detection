import streamlit as st
import cv2
from ultralytics import YOLO
import threading
import queue
import time
import os

# Load pre-trained YOLOv11 model with fallback
@st.cache_resource
def load_model():
    model_path = r"E:\Office_project\People_detection\model\yolo11n.pt"  # Fixed raw string
    fallback_path = r"E:\Office_project\People_detection\model\yolov11s.pt"  # Fallback
    
    if os.path.exists(model_path):
        st.sidebar.info(f"Using local model: {model_path}")
        try:
            return YOLO(model_path)
        except Exception as e:
            st.error(f"Failed to load {model_path}: {str(e)}")
            return None
    
    st.sidebar.info(f"Attempting to download: {model_path}")
    try:
        model = YOLO(model_path)
        st.sidebar.success(f"Downloaded and loaded: {model_path}")
        return model
    except Exception as e:
        st.sidebar.warning(f"Failed to download {model_path}: {str(e)}")
    
    st.sidebar.info(f"Trying fallback model: {fallback_path}")
    try:
        model = YOLO(fallback_path)
        st.sidebar.success(f"Downloaded and loaded: {fallback_path}")
        return model
    except Exception as e:
        st.error(f"Failed to load any model: {str(e)}. Please manually download 'yolo11n.pt' from https://github.com/ultralytics/assets/releases.")
        return None

# Display tracker options
def display_tracker_options():
    display_tracker = st.sidebar.radio("Display Tracker", ('Yes', 'No'))
    is_display_tracker = display_tracker == 'Yes'
    if is_display_tracker:
        tracker_type = st.sidebar.radio("Tracker", ("bytetrack.yaml", "botsort.yaml"))
        return is_display_tracker, tracker_type
    return is_display_tracker, None

# Process RTSP stream in thread, put processed frames in queue
def process_rtsp_stream(rtsp_url, conf, model, is_display_tracker, tracker, frame_queue, stop_event):
    if not model:
        return
    
    vid_cap = cv2.VideoCapture(rtsp_url)
    if not vid_cap.isOpened():
        print(f"Failed to open RTSP stream: {rtsp_url}. Verify URL and network.")  # Use print for thread-safe logging
        return
    
    vid_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffering
    while not stop_event.is_set() and vid_cap.isOpened():
        success, image = vid_cap.read()
        if success:
            image = cv2.resize(image, (720, int(720 * (9 / 16))))
            if is_display_tracker:
                res = model.track(image, conf=conf, persist=True, tracker=tracker, classes=[0])
            else:
                res = model.predict(image, conf=conf, classes=[0])
            res_plotted = res[0].plot()
            if not frame_queue.full():  # Avoid backlog
                frame_queue.put(res_plotted)
        else:
            vid_cap.release()
            vid_cap = cv2.VideoCapture(rtsp_url)  # Reconnect
        time.sleep(0.03)  # Control FPS
    vid_cap.release()

# Main app
def main():
    st.title("Multi-Camera Person Detection and Tracking (Side-by-Side Views)")

    model = load_model()
    if not model:
        return

    rtsp_inputs = st.sidebar.text_input("RTSP URLs", "rtsp://admin:Admin@123@192.168.1.4:554, rtsp://admin:Admin@123@192.168.1.9:554")
    rtsp_urls = [url.strip() for url in rtsp_inputs.split(",") if url.strip()]

    conf = st.sidebar.slider("Confidence Threshold", min_value=0.0, max_value=1.0, value=0.5, step=0.01)
    is_display_tracker, tracker = display_tracker_options()

    # Initialize session state
    if "detection_running" not in st.session_state:
        st.session_state.detection_running = False
        st.session_state.threads = []
        st.session_state.stop_events = []
        st.session_state.frame_queues = []
        st.session_state.st_frames = []
        st.session_state.columns = []

    if st.sidebar.button("Start Detection"):
        if not rtsp_urls:
            st.sidebar.error("Please enter at least one RTSP URL.")
            return

        st.session_state.detection_running = True

        # Create side-by-side columns
        st.session_state.columns = st.columns(len(rtsp_urls))

        st.session_state.threads = []
        st.session_state.stop_events = []
        st.session_state.frame_queues = []
        st.session_state.st_frames = []

        for i, (col, rtsp_url) in enumerate(zip(st.session_state.columns, rtsp_urls)):
            with col:
                st.header(f"Camera {i+1}: {rtsp_url}")
                st_frame = st.empty()
                st.session_state.st_frames.append(st_frame)
            stop_event = threading.Event()
            st.session_state.stop_events.append(stop_event)
            frame_queue = queue.Queue(maxsize=1)  # Latest frame only
            st.session_state.frame_queues.append(frame_queue)
            thread = threading.Thread(target=process_rtsp_stream, args=(rtsp_url, conf, model, is_display_tracker, tracker, frame_queue, stop_event))
            thread.daemon = True
            st.session_state.threads.append(thread)
            thread.start()

    if st.session_state.detection_running:
        # Update UI in main thread using columns
        for i in range(len(rtsp_urls)):
            frame_queue = st.session_state.frame_queues[i]
            st_frame = st.session_state.st_frames[i]
            if not frame_queue.empty():
                res_plotted = frame_queue.get()
                with st.session_state.columns[i]:
                    st_frame.image(res_plotted, caption='Detected Video', channels="BGR", use_container_width=True)

        time.sleep(0.03)  # Control update rate
        st.rerun()  # Refresh UI

    if st.sidebar.button("Stop Detection"):
        st.session_state.detection_running = False
        for stop_event in st.session_state.stop_events:
            stop_event.set()
        for thread in st.session_state.threads:
            thread.join(timeout=1.0)
        st.session_state.threads = []
        st.session_state.stop_events = []
        st.session_state.frame_queues = []
        st.session_state.st_frames = []
        st.session_state.columns = []
        st.sidebar.success("Detection stopped.")
        st.rerun()

if __name__ == "__main__":
    main()