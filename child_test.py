import streamlit as st
import cv2
from ultralytics import YOLO
import threading
import queue
import time
import os
from shapely.geometry import Point, Polygon
import tempfile

# Child Threshold (calibrate: pixels for ~1.2m height)
CHILD_HEIGHT_THRESHOLD = 200  # Adjust based on camera (test with known heights)

# Zones per camera (polygons: list of [x, y] points, normalized to 720x405)
ZONES = {
    0: {  # Camera 1 (e.g., Entrance/Gate)
        "villa_entry": Polygon([[100, 100], [200, 100], [200, 200], [100, 200]]),
        "main_gate": Polygon([[500, 100], [600, 100], [600, 200], [500, 200]]),
    },
    1: {  # Camera 2 (e.g., Pool)
        "pool_approach": Polygon([[100, 300], [200, 300], [200, 400], [100, 400]]),
        "pool_area": Polygon([[300, 300], [400, 300], [400, 400], [300, 400]]),
    }
}

# Track states (global for simplicity; use dict per ID)
track_states = {}  # {track_id: {'zone': 'zone_name', 'class': 'child/adult', 'last_alert': time}}
ALERT_COOLDOWN = 60  # Seconds
ALERT_LOG = []  # List to store recent alerts

# Load pre-trained YOLOv11 model with fallback
@st.cache_resource
def load_model():
    model_path = r"E:\Office_project\People_detection\model\yolo11n.pt"
    fallback_path = r"E:\Office_project\People_detection\model\yolov11s.pt"
    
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
        st.error(f"Failed to load any model: {str(e)}. Please manually download 'yolo11n.pt'.")
        return None

# Display tracker options
def display_tracker_options():
    display_tracker = st.sidebar.radio("Display Tracker", ('Yes', 'No'))
    is_display_tracker = display_tracker == 'Yes'
    if is_display_tracker:
        tracker_type = st.sidebar.radio("Tracker", ("bytetrack.yaml", "botsort.yaml"))
        return is_display_tracker, tracker_type
    return is_display_tracker, None

# Enhanced detection processing with better child classification
def process_detections_with_alerts(detections, cam_id, image_height):
    global track_states, ALERT_LOG
    current_alerts = []
    
    # Clear old track states for this frame
    current_frame_tracks = set()
    
    for box in detections:
        bbox = box.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2]
        height = bbox[3] - bbox[1]
        
        # Better child classification based on relative height to image
        height_ratio = height / image_height
        # Adjust these thresholds based on your camera setup
        person_class = 'child' if height_ratio < 0.6 or height < CHILD_HEIGHT_THRESHOLD else 'adult'
        
        track_id = int(box.id[0]) if box.id is not None else -1
        current_frame_tracks.add(track_id)
        
        centroid = Point((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
        
        # Find current zone
        current_zone = None
        for zone_name, poly in ZONES.get(cam_id, {}).items():
            if poly.contains(centroid):
                current_zone = zone_name
                break
        
        # Update state
        track_states[track_id] = {
            'zone': current_zone, 
            'class': person_class, 
            'last_alert': track_states.get(track_id, {}).get('last_alert', 0),
            'height': height,
            'height_ratio': height_ratio
        }
    
    # Check for child-alone alerts after processing all detections
    children_present = [tid for tid, state in track_states.items() if state['class'] == 'child' and tid in current_frame_tracks]
    adults_present = [tid for tid, state in track_states.items() if state['class'] == 'adult' and tid in current_frame_tracks]
    
    for child_id in children_present:
        state = track_states[child_id]
        if len(adults_present) == 0 and time.time() - state['last_alert'] > ALERT_COOLDOWN:
            zone_text = f" in {state['zone']}" if state['zone'] else ""
            alert_msg = f"⚠️ ALERT: Child (ID: {child_id}) detected alone{zone_text}!"
            current_alerts.append(alert_msg)
            ALERT_LOG.append(f"{time.strftime('%H:%M:%S')} - {alert_msg}")
            if len(ALERT_LOG) > 5:  # Keep last 5 alerts
                ALERT_LOG.pop(0)
            track_states[child_id]['last_alert'] = time.time()
    
    # Clean up old track states
    active_tracks = current_frame_tracks
    track_states = {tid: state for tid, state in track_states.items() if tid in active_tracks}
    
    return current_alerts

# Process RTSP stream with enhanced detection
def process_rtsp_stream(rtsp_url, conf, model, is_display_tracker, tracker, frame_queue, stop_event, cam_id):
    if not model:
        return
    
    vid_cap = cv2.VideoCapture(rtsp_url)
    if not vid_cap.isOpened():
        print(f"Failed to open RTSP stream: {rtsp_url}")
        return
    
    vid_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    while not stop_event.is_set():
        if not vid_cap.isOpened():
            break
            
        success, image = vid_cap.read()
        if not success:
            vid_cap.release()
            vid_cap = cv2.VideoCapture(rtsp_url)
            continue
            
        image = cv2.resize(image, (720, int(720 * (9 / 16))))
        
        if is_display_tracker:
            res = model.track(image, conf=conf, persist=True, tracker=tracker, classes=[0])
        else:
            res = model.predict(image, conf=conf, classes=[0])
        
        # Process detections and get alerts
        detections = res[0].boxes
        current_alerts = process_detections_with_alerts(detections, cam_id, image.shape[0])
        
        # Draw bounding boxes and labels
        res_plotted = res[0].plot()
        
        # Add child/adult labels and alerts overlay
        for box in detections:
            bbox = box.xyxy[0].cpu().numpy()
            track_id = int(box.id[0]) if box.id is not None else -1
            if track_id in track_states:
                state = track_states[track_id]
                label = f"ID:{track_id} {state['class']} (h:{state['height']:.0f})"
                cv2.putText(res_plotted, label, (int(bbox[0]), int(bbox[1]-10)), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0) if state['class'] == 'adult' else (0, 0, 255), 2)
        
        # Add alerts at bottom of video
        if current_alerts:
            y_offset = res_plotted.shape[0] - 60
            for i, alert in enumerate(current_alerts[-3:]):  # Show max 3 alerts
                cv2.rectangle(res_plotted, (0, y_offset - 25), (res_plotted.shape[1], y_offset + 5), (0, 0, 255), -1)
                cv2.putText(res_plotted, alert, (10, y_offset - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                y_offset -= 30
        
        if not frame_queue.full():
            frame_queue.put(res_plotted)
            
        time.sleep(0.03)
    
    vid_cap.release()

# Process video file with enhanced detection
def process_video_stream(video_path, conf, model, is_display_tracker, tracker, frame_queue, stop_event, cam_id):
    if not model:
        return
    
    vid_cap = cv2.VideoCapture(video_path)
    if not vid_cap.isOpened():
        print(f"Failed to open video: {video_path}")
        return
    
    while not stop_event.is_set():
        success, image = vid_cap.read()
        if not success:
            vid_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Loop video
            continue
            
        image = cv2.resize(image, (720, int(720 * (9 / 16))))
        
        if is_display_tracker:
            res = model.track(image, conf=conf, persist=True, tracker=tracker, classes=[0])
        else:
            res = model.predict(image, conf=conf, classes=[0])
        
        # Process detections and get alerts
        detections = res[0].boxes
        current_alerts = process_detections_with_alerts(detections, cam_id, image.shape[0])
        
        # Draw bounding boxes and labels
        res_plotted = res[0].plot()
        
        # Add child/adult labels
        for box in detections:
            bbox = box.xyxy[0].cpu().numpy()
            track_id = int(box.id[0]) if box.id is not None else -1
            if track_id in track_states:
                state = track_states[track_id]
                label = f"ID:{track_id} {state['class']} (h:{state['height']:.0f})"
                cv2.putText(res_plotted, label, (int(bbox[0]), int(bbox[1]-10)), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0) if state['class'] == 'adult' else (0, 0, 255), 2)
        
        # Add alerts at bottom of video
        if current_alerts:
            y_offset = res_plotted.shape[0] - 60
            for i, alert in enumerate(current_alerts[-3:]):  # Show max 3 alerts
                cv2.rectangle(res_plotted, (0, y_offset - 25), (res_plotted.shape[1], y_offset + 5), (0, 0, 255), -1)
                cv2.putText(res_plotted, alert, (10, y_offset - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                y_offset -= 30
        
        if not frame_queue.full():
            frame_queue.put(res_plotted)
            
        time.sleep(0.03)
    
    vid_cap.release()

# Main app with improved button handling
def main():
    st.title("Child Detection and Alert System")

    model = load_model()
    if not model:
        return

    input_mode = st.sidebar.radio("Input Mode", ("RTSP", "Upload Videos"))

    sources = []
    is_video_mode = input_mode == "Upload Videos"
    temp_paths = []
    
    if is_video_mode:
        uploaded_videos = st.sidebar.file_uploader("Upload Videos", accept_multiple_files=True, type=['mp4', 'avi', 'mov'])
        if uploaded_videos:
            for video in uploaded_videos:
                with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp:
                    tmp.write(video.read())
                    temp_paths.append(tmp.name)
            sources = temp_paths
    else:
        rtsp_inputs = st.sidebar.text_input("RTSP URLs (comma-separated)", 
                                          "rtsp://admin:Admin@123@192.168.1.2:554/stream1, rtsp://admin:Admin@123@192.168.1.9:554/stream2")
        sources = [url.strip() for url in rtsp_inputs.split(",") if url.strip()]

    conf = st.sidebar.slider("Confidence Threshold", min_value=0.0, max_value=1.0, value=0.5, step=0.01)
    
    # Add child height threshold adjustment
    global CHILD_HEIGHT_THRESHOLD
    CHILD_HEIGHT_THRESHOLD = st.sidebar.slider("Child Height Threshold (pixels)", 
                                             min_value=100, max_value=400, value=200, step=10)
    
    is_display_tracker, tracker = display_tracker_options()

    # Initialize session state
    if "detection_running" not in st.session_state:
        st.session_state.detection_running = False
        st.session_state.threads = []
        st.session_state.stop_events = []
        st.session_state.frame_queues = []
        st.session_state.st_frames = []
        st.session_state.columns = []
        st.session_state.temp_paths = []

    # Improved button handling
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        start_button = st.button("▶️ Start", disabled=st.session_state.detection_running)
    with col2:
        stop_button = st.button("⏹️ Stop", disabled=not st.session_state.detection_running)

    if start_button and not st.session_state.detection_running:
        if not sources:
            st.sidebar.error("Please provide inputs (RTSP URLs or uploaded videos).")
        else:
            st.session_state.detection_running = True
            if is_video_mode:
                st.session_state.temp_paths = temp_paths

            # Clear previous states
            global track_states, ALERT_LOG
            track_states.clear()
            ALERT_LOG.clear()

            # Create side-by-side columns
            st.session_state.columns = st.columns(len(sources))
            st.session_state.threads = []
            st.session_state.stop_events = []
            st.session_state.frame_queues = []
            st.session_state.st_frames = []

            process_func = process_video_stream if is_video_mode else process_rtsp_stream

            for i, (col, source) in enumerate(zip(st.session_state.columns, sources)):
                with col:
                    st.header(f"Source {i+1}: {os.path.basename(source) if is_video_mode else source}")
                    st_frame = st.empty()
                    st.session_state.st_frames.append(st_frame)
                
                stop_event = threading.Event()
                st.session_state.stop_events.append(stop_event)
                frame_queue = queue.Queue(maxsize=1)
                st.session_state.frame_queues.append(frame_queue)
                thread = threading.Thread(target=process_func, 
                                        args=(source, conf, model, is_display_tracker, tracker, frame_queue, stop_event, i))
                thread.daemon = True
                st.session_state.threads.append(thread)
                thread.start()

    if stop_button and st.session_state.detection_running:
        st.session_state.detection_running = False
        
        # Signal all threads to stop
        for stop_event in st.session_state.stop_events:
            stop_event.set()
        
        # Wait for threads to finish with longer timeout
        for thread in st.session_state.threads:
            if thread.is_alive():
                thread.join(timeout=5.0)
        
        # Force cleanup if threads are still running
        st.session_state.threads = [t for t in st.session_state.threads if not t.is_alive()]
        
        # Clean up temp files
        for path in st.session_state.temp_paths:
            if os.path.exists(path):
                try:
                    os.unlink(path)
                except:
                    pass
        
        # Reset all states
        st.session_state.temp_paths = []
        st.session_state.threads = []
        st.session_state.stop_events = []
        st.session_state.frame_queues = []
        st.session_state.st_frames = []
        st.session_state.columns = []
        
        # Clear global states
        track_states.clear()
        ALERT_LOG.clear()
        
        st.sidebar.success("Detection stopped successfully!")
        st.rerun()

    # Display frames
    if st.session_state.detection_running:
        for i in range(len(st.session_state.st_frames)):
            if i < len(st.session_state.frame_queues):
                frame_queue = st.session_state.frame_queues[i]
                st_frame = st.session_state.st_frames[i]
                if not frame_queue.empty():
                    res_plotted = frame_queue.get()
                    st_frame.image(res_plotted, caption='Detected Video', channels="BGR", use_container_width=True)
        
        time.sleep(0.03)
        st.rerun()

if __name__ == "__main__":
    main()
