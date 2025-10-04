import streamlit as st
import cv2
from ultralytics import YOLO
import threading
import queue
import time
import os
from shapely.geometry import Point, Polygon
import tempfile
import numpy as np
import shutil
from datetime import datetime

# Child Threshold (calibrate: pixels for ~1.2m height)
CHILD_HEIGHT_THRESHOLD = 200  # Adjust based on camera (test with known heights)

# Enhanced Zones per camera with SAFE (inside) and DANGER (outside gate) zones
ZONES = {
    0: {  # Camera 1 (e.g., Entrance/Gate)
        "safe_zone": Polygon([[50, 200], [670, 200], [670, 400], [50, 400]]),  # Inside building
        "gate_area": Polygon([[200, 100], [520, 100], [520, 250], [200, 250]]),  # Gate transition
        "danger_zone": Polygon([[50, 50], [670, 50], [670, 180], [50, 180]]),  # Outside gate
    },
    1: {  # Camera 2 (e.g., Pool)
        "safe_zone": Polygon([[50, 200], [670, 200], [670, 400], [50, 400]]),
        "pool_danger": Polygon([[100, 50], [620, 50], [620, 180], [100, 180]]),
        "pool_area": Polygon([[200, 180], [520, 180], [520, 300], [200, 300]]),
    }
}

# Track states with enhanced monitoring
track_states = {}  # {track_id: {'zone': 'zone_name', 'class': 'child/adult', 'status': 'safe/danger', 'alert_active': bool, 'last_seen': time}}
ALERT_COOLDOWN = 5  # Seconds between repeat alerts for same child
PERSISTENT_ALERTS = {}  # {child_id: {'message': str, 'start_time': time, 'cam_id': int}}
ALERT_LOG = []  # List to store recent alerts

# Output directory for saving videos (in current working directory)
OUTPUT_DIR = os.path.join(os.getcwd(), "detection_outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Function to clear temp files
def clear_temp_files():
    """Clear temporary video files"""
    temp_dir = tempfile.gettempdir()
    deleted_count = 0
    try:
        for filename in os.listdir(temp_dir):
            if filename.endswith(('.mp4', '.avi', '.mov', '.tmp')):
                file_path = os.path.join(temp_dir, filename)
                try:
                    if os.path.isfile(file_path):
                        os.unlink(file_path)
                        deleted_count += 1
                except Exception as e:
                    print(f"Error deleting {file_path}: {e}")
        return deleted_count
    except Exception as e:
        print(f"Error accessing temp directory: {e}")
        return 0

# Function to get temp folder size
def get_temp_folder_size():
    """Get the size of temp folder in MB"""
    temp_dir = tempfile.gettempdir()
    total_size = 0
    video_count = 0
    try:
        for filename in os.listdir(temp_dir):
            if filename.endswith(('.mp4', '.avi', '.mov', '.tmp')):
                file_path = os.path.join(temp_dir, filename)
                if os.path.isfile(file_path):
                    total_size += os.path.getsize(file_path)
                    video_count += 1
        return total_size / (1024 * 1024), video_count  # Convert to MB
    except Exception as e:
        return 0, 0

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

# Determine zone type (safe/danger/gate)
def get_zone_type(zone_name):
    if zone_name and 'safe' in zone_name.lower():
        return 'safe'
    elif zone_name and ('danger' in zone_name.lower() or 'outside' in zone_name.lower()):
        return 'danger'
    elif zone_name and 'gate' in zone_name.lower():
        return 'gate'
    return 'unknown'

# Enhanced detection processing with gate crossing alerts
def process_detections_with_alerts(detections, cam_id, image_height):
    global track_states, ALERT_LOG, PERSISTENT_ALERTS
    current_time = time.time()
    current_alerts = []
    
    # Clear old track states for this frame
    current_frame_tracks = set()
    
    for box in detections:
        bbox = box.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2]
        height = bbox[3] - bbox[1]
        
        # Better child classification based on relative height to image
        height_ratio = height / image_height
        person_class = 'child' if height_ratio < 0.6 or height < CHILD_HEIGHT_THRESHOLD else 'adult'
        
        track_id = int(box.id[0]) if box.id is not None else -1
        if track_id == -1:
            continue
            
        current_frame_tracks.add(track_id)
        
        centroid = Point((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
        
        # Find current zone
        current_zone = None
        zone_type = 'unknown'
        for zone_name, poly in ZONES.get(cam_id, {}).items():
            if poly.contains(centroid):
                current_zone = zone_name
                zone_type = get_zone_type(zone_name)
                break
        
        # Get previous state
        prev_state = track_states.get(track_id, {})
        prev_zone = prev_state.get('zone')
        prev_status = prev_state.get('status', 'safe')
        
        # Determine current status
        current_status = 'safe'
        if person_class == 'child':
            if zone_type == 'danger':
                current_status = 'danger'
            elif zone_type == 'gate' and prev_status == 'danger':
                # Child still in danger if coming from danger zone
                current_status = 'danger'
        
        # Update state
        track_states[track_id] = {
            'zone': current_zone,
            'class': person_class,
            'status': current_status,
            'last_seen': current_time,
            'height': height,
            'height_ratio': height_ratio,
            'alert_active': prev_state.get('alert_active', False)
        }
        
        # Check for gate crossing alert (child moving from safe to danger or in danger zone)
        if person_class == 'child':
            if current_status == 'danger':
                # Child is in danger zone
                if track_id not in PERSISTENT_ALERTS:
                    # New alert
                    alert_msg = f"🚨 CRITICAL: Child (ID:{track_id}) crossed the gate! Currently in DANGER ZONE!"
                    PERSISTENT_ALERTS[track_id] = {
                        'message': alert_msg,
                        'start_time': current_time,
                        'cam_id': cam_id,
                        'last_alert_time': current_time
                    }
                    ALERT_LOG.append(f"{time.strftime('%H:%M:%S')} - {alert_msg}")
                    if len(ALERT_LOG) > 10:
                        ALERT_LOG.pop(0)
                    track_states[track_id]['alert_active'] = True
                else:
                    # Continue existing alert
                    if current_time - PERSISTENT_ALERTS[track_id]['last_alert_time'] > ALERT_COOLDOWN:
                        PERSISTENT_ALERTS[track_id]['last_alert_time'] = current_time
            else:
                # Child returned to safe zone
                if track_id in PERSISTENT_ALERTS:
                    duration = int(current_time - PERSISTENT_ALERTS[track_id]['start_time'])
                    resolution_msg = f"✅ Child (ID:{track_id}) returned to safe zone after {duration}s"
                    ALERT_LOG.append(f"{time.strftime('%H:%M:%S')} - {resolution_msg}")
                    del PERSISTENT_ALERTS[track_id]
                    track_states[track_id]['alert_active'] = False
    
    # Clean up old persistent alerts for tracks no longer detected
    stale_alerts = []
    for child_id in PERSISTENT_ALERTS:
        if child_id not in current_frame_tracks:
            if current_time - track_states.get(child_id, {}).get('last_seen', 0) > 3:
                stale_alerts.append(child_id)
    
    for child_id in stale_alerts:
        ALERT_LOG.append(f"{time.strftime('%H:%M:%S')} - ⚠️ Child (ID:{child_id}) lost from view (still in danger)")
        # Keep alert active but mark as lost
    
    # Get current active alerts
    for child_id, alert_info in PERSISTENT_ALERTS.items():
        if child_id in current_frame_tracks:
            current_alerts.append(alert_info['message'])
        else:
            current_alerts.append(f"⚠️ Child (ID:{child_id}) LOST FROM VIEW - Last seen in DANGER ZONE!")
    
    # Clean up old track states (not seen for 5 seconds)
    tracks_to_remove = []
    for tid, state in track_states.items():
        if current_time - state.get('last_seen', 0) > 5:
            tracks_to_remove.append(tid)
    
    for tid in tracks_to_remove:
        if tid in PERSISTENT_ALERTS:
            del PERSISTENT_ALERTS[tid]
        del track_states[tid]
    
    return current_alerts

# Draw zones on frame for visualization
def draw_zones(frame, cam_id, alpha=0.3):
    overlay = frame.copy()
    
    for zone_name, poly in ZONES.get(cam_id, {}).items():
        zone_type = get_zone_type(zone_name)
        points = np.array(poly.exterior.coords, dtype=np.int32)
        
        # Color based on zone type
        if zone_type == 'safe':
            color = (0, 255, 0)  # Green
        elif zone_type == 'danger':
            color = (0, 0, 255)  # Red
        else:
            color = (255, 255, 0)  # Yellow for gate
        
        cv2.polylines(overlay, [points], True, color, 2)
        cv2.fillPoly(overlay, [points], color)
        
        # Add zone label
        centroid = poly.centroid
        cv2.putText(overlay, zone_name, (int(centroid.x), int(centroid.y)),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    # Blend overlay with original frame
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    return frame

# Process RTSP stream with enhanced detection and recording
def process_rtsp_stream(rtsp_url, conf, model, is_display_tracker, tracker, frame_queue, stop_event, cam_id, show_zones, video_writer_queue=None):
    if not model:
        return
    
    vid_cap = cv2.VideoCapture(rtsp_url)
    if not vid_cap.isOpened():
        print(f"Failed to open RTSP stream: {rtsp_url}")
        return
    
    vid_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    # Setup video writer for recording
    video_writer = None
    if video_writer_queue is not None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(OUTPUT_DIR, f"camera_{cam_id}_{timestamp}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = 30
        frame_size = (720, int(720 * (9 / 16)))
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, frame_size)
        video_writer_queue.put(output_path)  # Store path for later reference
    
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
        
        # Create base frame with zones if enabled
        res_plotted = res[0].plot()
        if show_zones:
            res_plotted = draw_zones(res_plotted, cam_id)
        
        # Draw custom bounding boxes with color coding
        for box in detections:
            bbox = box.xyxy[0].cpu().numpy()
            track_id = int(box.id[0]) if box.id is not None else -1
            
            if track_id in track_states:
                state = track_states[track_id]
                
                # Determine box color based on status
                if state['class'] == 'child':
                    if state['status'] == 'danger':
                        box_color = (0, 0, 255)  # Red for danger
                        thickness = 4
                    else:
                        box_color = (0, 255, 0)  # Green for safe
                        thickness = 3
                else:
                    box_color = (255, 255, 0)  # Yellow for adults
                    thickness = 2
                
                # Draw bounding box
                cv2.rectangle(res_plotted, 
                            (int(bbox[0]), int(bbox[1])), 
                            (int(bbox[2]), int(bbox[3])), 
                            box_color, thickness)
                
                # Create label with status
                status_emoji = "🚨" if state['status'] == 'danger' else "✓"
                label = f"{status_emoji} ID:{track_id} {state['class'].upper()}"
                zone_text = f" [{state['zone']}]" if state['zone'] else ""
                
                # Draw label background
                label_size, _ = cv2.getTextSize(label + zone_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(res_plotted,
                            (int(bbox[0]), int(bbox[1] - label_size[1] - 10)),
                            (int(bbox[0] + label_size[0]), int(bbox[1])),
                            box_color, -1)
                
                # Draw label text
                cv2.putText(res_plotted, label + zone_text, 
                          (int(bbox[0]), int(bbox[1] - 5)), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Add persistent alerts overlay at bottom
        if current_alerts:
            alert_height = min(len(current_alerts) * 35 + 20, 150)
            y_start = res_plotted.shape[0] - alert_height
            
            # Semi-transparent red background
            overlay = res_plotted.copy()
            cv2.rectangle(overlay, (0, y_start), (res_plotted.shape[1], res_plotted.shape[0]), (0, 0, 139), -1)
            cv2.addWeighted(overlay, 0.7, res_plotted, 0.3, 0, res_plotted)
            
            y_offset = y_start + 25
            for alert in current_alerts[:4]:  # Show max 4 alerts
                cv2.putText(res_plotted, alert, (10, y_offset), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                y_offset += 35
        
        if not frame_queue.full():
            frame_queue.put(res_plotted)
        
        # Write frame to output video
        if video_writer is not None:
            video_writer.write(res_plotted)
            
        time.sleep(0.03)
    
    # Release resources
    vid_cap.release()
    if video_writer is not None:
        video_writer.release()

# Process video file with enhanced detection and recording
def process_video_stream(video_path, conf, model, is_display_tracker, tracker, frame_queue, stop_event, cam_id, show_zones, video_writer_queue=None):
    if not model:
        return
    
    vid_cap = cv2.VideoCapture(video_path)
    if not vid_cap.isOpened():
        print(f"Failed to open video: {video_path}")
        return
    
    # Setup video writer for recording
    video_writer = None
    if video_writer_queue is not None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(OUTPUT_DIR, f"processed_{cam_id}_{timestamp}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = 30
        frame_size = (720, int(720 * (9 / 16)))
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, frame_size)
        video_writer_queue.put(output_path)  # Store path for later reference
    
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
        
        # Create base frame with zones if enabled
        res_plotted = res[0].plot()
        if show_zones:
            res_plotted = draw_zones(res_plotted, cam_id)
        
        # Draw custom bounding boxes with color coding
        for box in detections:
            bbox = box.xyxy[0].cpu().numpy()
            track_id = int(box.id[0]) if box.id is not None else -1
            
            if track_id in track_states:
                state = track_states[track_id]
                
                # Determine box color based on status
                if state['class'] == 'child':
                    if state['status'] == 'danger':
                        box_color = (0, 0, 255)  # Red for danger
                        thickness = 4
                    else:
                        box_color = (0, 255, 0)  # Green for safe
                        thickness = 3
                else:
                    box_color = (255, 255, 0)  # Yellow for adults
                    thickness = 2
                
                # Draw bounding box
                cv2.rectangle(res_plotted, 
                            (int(bbox[0]), int(bbox[1])), 
                            (int(bbox[2]), int(bbox[3])), 
                            box_color, thickness)
                
                # Create label with status
                status_emoji = "🚨" if state['status'] == 'danger' else "✓"
                label = f"{status_emoji} ID:{track_id} {state['class'].upper()}"
                zone_text = f" [{state['zone']}]" if state['zone'] else ""
                
                # Draw label background
                label_size, _ = cv2.getTextSize(label + zone_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(res_plotted,
                            (int(bbox[0]), int(bbox[1] - label_size[1] - 10)),
                            (int(bbox[0] + label_size[0]), int(bbox[1])),
                            box_color, -1)
                
                # Draw label text
                cv2.putText(res_plotted, label + zone_text, 
                          (int(bbox[0]), int(bbox[1] - 5)), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Add persistent alerts overlay
        if current_alerts:
            alert_height = min(len(current_alerts) * 35 + 20, 150)
            y_start = res_plotted.shape[0] - alert_height
            
            overlay = res_plotted.copy()
            cv2.rectangle(overlay, (0, y_start), (res_plotted.shape[1], res_plotted.shape[0]), (0, 0, 139), -1)
            cv2.addWeighted(overlay, 0.7, res_plotted, 0.3, 0, res_plotted)
            
            y_offset = y_start + 25
            for alert in current_alerts[:4]:
                cv2.putText(res_plotted, alert, (10, y_offset), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                y_offset += 35
        
        if not frame_queue.full():
            frame_queue.put(res_plotted)
        
        # Write frame to output video
        if video_writer is not None:
            video_writer.write(res_plotted)
            
        time.sleep(0.03)
    
    # Release resources
    vid_cap.release()
    if video_writer is not None:
        video_writer.release()

# Main app with improved UI
def main():
    st.set_page_config(page_title="Child Safety Monitor", layout="wide")
    st.title("🛡️ Child Gate Crossing Detection & Alert System")

    model = load_model()
    if not model:
        return

    # Sidebar configuration
    st.sidebar.header("📹 Input Configuration")
    input_mode = st.sidebar.radio("Input Mode", ("RTSP", "Upload Videos"))

    sources = []
    is_video_mode = input_mode == "Upload Videos"
    temp_paths = []
    
    # Storage location selector
    st.sidebar.header("💾 Storage Settings")
    save_location = st.sidebar.radio("Save Uploaded Videos To:", 
                                     ("Temp Folder (Auto-cleanup)", "Working Directory"))
    use_temp = save_location == "Temp Folder (Auto-cleanup)"
    
    if is_video_mode:
        uploaded_videos = st.sidebar.file_uploader("Upload Videos", accept_multiple_files=True, type=['mp4', 'avi', 'mov'])
        if uploaded_videos:
            for idx, video in enumerate(uploaded_videos):
                if use_temp:
                    # Save to temp folder
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp:
                        tmp.write(video.read())
                        temp_paths.append(tmp.name)
                else:
                    # Save to working directory
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    save_path = os.path.join(OUTPUT_DIR, f"uploaded_{timestamp}_{idx}_{video.name}")
                    with open(save_path, 'wb') as f:
                        f.write(video.read())
                    temp_paths.append(save_path)
                    st.sidebar.success(f"Saved to: {save_path}")
            sources = temp_paths
    else:
        rtsp_inputs = st.sidebar.text_input("RTSP URLs (comma-separated)", 
                                          "rtsp://admin:Admin@123@192.168.1.2:554/stream1")
        sources = [url.strip() for url in rtsp_inputs.split(",") if url.strip()]

    st.sidebar.header("⚙️ Detection Settings")
    conf = st.sidebar.slider("Confidence Threshold", min_value=0.0, max_value=1.0, value=0.5, step=0.01)
    
    global CHILD_HEIGHT_THRESHOLD
    CHILD_HEIGHT_THRESHOLD = st.sidebar.slider("Child Height Threshold (pixels)", 
                                             min_value=100, max_value=400, value=200, step=10)
    
    show_zones = st.sidebar.checkbox("Show Safety Zones", value=True)
    
    is_display_tracker, tracker = display_tracker_options()
    
    # Temp folder management
    st.sidebar.header("🗑️ Cleanup Options")
    temp_size_mb, temp_count = get_temp_folder_size()
    st.sidebar.info(f"Temp Videos: {temp_count} files ({temp_size_mb:.2f} MB)")
    
    if st.sidebar.button("🧹 Clear Temp Folder", use_container_width=True):
        deleted = clear_temp_files()
        st.sidebar.success(f"✅ Deleted {deleted} temporary files!")
        st.rerun()
    
    # Show output directory info
    st.sidebar.info(f"📁 Output Directory:\n`{OUTPUT_DIR}`")

    # Initialize session state
    if "detection_running" not in st.session_state:
        st.session_state.detection_running = False
        st.session_state.threads = []
        st.session_state.stop_events = []
        st.session_state.frame_queues = []
        st.session_state.video_writer_queues = []
        st.session_state.output_paths = []
        st.session_state.st_frames = []
        st.session_state.columns = []
        st.session_state.temp_paths = []

    # Control buttons
    st.sidebar.header("🎮 Controls")
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        start_button = st.button("▶️ Start Detection", disabled=st.session_state.detection_running, use_container_width=True)
    with col2:
        stop_button = st.button("⏹️ Stop Detection", disabled=not st.session_state.detection_running, use_container_width=True)

    if start_button and not st.session_state.detection_running:
        if not sources:
            st.sidebar.error("Please provide inputs (RTSP URLs or uploaded videos).")
        else:
            st.session_state.detection_running = True
            st.session_state.use_temp_storage = use_temp  # Store for cleanup logic
            if is_video_mode:
                st.session_state.temp_paths = temp_paths

            # Clear previous states
            global track_states, ALERT_LOG, PERSISTENT_ALERTS
            track_states.clear()
            ALERT_LOG.clear()
            PERSISTENT_ALERTS.clear()

            # Create display layout
            st.session_state.columns = st.columns(len(sources))
            st.session_state.threads = []
            st.session_state.stop_events = []
            st.session_state.frame_queues = []
            st.session_state.video_writer_queues = []
            st.session_state.output_paths = []
            st.session_state.st_frames = []

            process_func = process_video_stream if is_video_mode else process_rtsp_stream

            for i, (col, source) in enumerate(zip(st.session_state.columns, sources)):
                with col:
                    st.subheader(f"📹 Camera {i+1}")
                    st.caption(f"{os.path.basename(source) if is_video_mode else source}")
                    st_frame = st.empty()
                    st.session_state.st_frames.append(st_frame)
                
                stop_event = threading.Event()
                st.session_state.stop_events.append(stop_event)
                frame_queue = queue.Queue(maxsize=1)
                st.session_state.frame_queues.append(frame_queue)
                video_writer_queue = queue.Queue(maxsize=1)
                st.session_state.video_writer_queues.append(video_writer_queue)
                
                thread = threading.Thread(target=process_func, 
                                        args=(source, conf, model, is_display_tracker, tracker, 
                                              frame_queue, stop_event, i, show_zones, video_writer_queue))
                thread.daemon = True
                st.session_state.threads.append(thread)
                thread.start()

    if stop_button and st.session_state.detection_running:
        st.session_state.detection_running = False
        
        # Signal all threads to stop
        for stop_event in st.session_state.stop_events:
            stop_event.set()
        
        # Wait for threads to finish
        for thread in st.session_state.threads:
            if thread.is_alive():
                thread.join(timeout=5.0)
        
        st.session_state.threads = [t for t in st.session_state.threads if not t.is_alive()]
        
        # Collect output video paths
        output_videos = []
        for vw_queue in st.session_state.video_writer_queues:
            if not vw_queue.empty():
                output_videos.append(vw_queue.get())
        
        # Clean up temp files only if using temp folder
        use_temp_flag = st.session_state.get('use_temp_storage', True)
        for path in st.session_state.temp_paths:
            if os.path.exists(path):
                try:
                    # Only delete if it's in temp directory
                    if use_temp_flag and tempfile.gettempdir() in path:
                        os.unlink(path)
                except Exception as e:
                    st.sidebar.warning(f"Could not delete: {os.path.basename(path)}")
        
        # Reset all states
        st.session_state.temp_paths = []
        st.session_state.threads = []
        st.session_state.stop_events = []
        st.session_state.frame_queues = []
        st.session_state.video_writer_queues = []
        st.session_state.st_frames = []
        st.session_state.columns = []
        
        track_states.clear()
        ALERT_LOG.clear()
        PERSISTENT_ALERTS.clear()
        
        # Display success message with saved video info
        st.sidebar.success("✅ Detection stopped successfully!")
        if output_videos:
            st.sidebar.success(f"🎥 Saved {len(output_videos)} video(s):")
            for video_path in output_videos:
                file_size = os.path.getsize(video_path) / (1024 * 1024)  # MB
                st.sidebar.info(f"📁 {os.path.basename(video_path)}\n({file_size:.2f} MB)")
        
        time.sleep(1)  # Give user time to see the message
        st.rerun()

    # Display frames
    if st.session_state.detection_running:
        # Show active alerts at top
        if PERSISTENT_ALERTS:
            alert_container = st.container()
            with alert_container:
                st.error("🚨 ACTIVE ALERTS")
                for child_id, alert_info in PERSISTENT_ALERTS.items():
                    duration = int(time.time() - alert_info['start_time'])
                    st.warning(f"{alert_info['message']} (Duration: {duration}s)")
        
        for i in range(len(st.session_state.st_frames)):
            if i < len(st.session_state.frame_queues):
                frame_queue = st.session_state.frame_queues[i]
                st_frame = st.session_state.st_frames[i]
                if not frame_queue.empty():
                    res_plotted = frame_queue.get()
                    st_frame.image(res_plotted, channels="BGR", use_container_width=True)
        
        time.sleep(0.03)
        st.rerun()

if __name__ == "__main__":
    main()