import streamlit as st
import cv2
from ultralytics import YOLO
import threading
import queue
import time
import os
from shapely.geometry import Point, Polygon, LineString
import tempfile
import numpy as np
from datetime import datetime
from scipy.spatial import distance as dist
import gc

# Global variables - declared at module level
CHILD_HEIGHT_THRESHOLD = 200  # pixels
track_states = {}
ALERT_COOLDOWN = 5
PERSISTENT_ALERTS = {}
ALERT_LOG = []
CV_ZONES_CACHE = {}
ZONE_REFRESH_INTERVAL = 600

# Output directory
OUTPUT_DIR = os.path.join(os.getcwd(), "detection_outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Computer Vision-based entrance detection using edge detection and line detection
def detect_entrance_with_cv(frame, cam_id):
    """
    Use traditional CV techniques to detect doors, gates, and boundaries
    Returns zones based on detected architectural features
    """
    global CV_ZONES_CACHE
    
    # Check cache
    current_time = time.time()
    if cam_id in CV_ZONES_CACHE:
        cache_entry = CV_ZONES_CACHE[cam_id]
        if current_time - cache_entry['timestamp'] < ZONE_REFRESH_INTERVAL:
            return cache_entry['zones'], cache_entry['debug_info']
    
    h, w = frame.shape[:2]
    debug_info = {'lines': [], 'perspective': 'unknown', 'entrance_detected': False}
    
    try:
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Edge detection
        edges = cv2.Canny(blurred, 50, 150, apertureSize=3)
        
        # Detect lines using Hough Transform
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, 
                               minLineLength=int(min(h, w) * 0.2), maxLineGap=20)
        
        vertical_lines = []
        horizontal_lines = []
        
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
                
                # Classify as vertical or horizontal
                if angle > 80 and angle < 100:  # Horizontal lines
                    horizontal_lines.append((x1, y1, x2, y2, y1))
                elif angle < 10 or angle > 170:  # Vertical lines
                    vertical_lines.append((x1, y1, x2, y2, x1))
        
        # Sort lines
        horizontal_lines.sort(key=lambda x: x[4])  # Sort by y-coordinate
        vertical_lines.sort(key=lambda x: x[4])    # Sort by x-coordinate
        
        debug_info['lines'] = {
            'horizontal': len(horizontal_lines),
            'vertical': len(vertical_lines)
        }
        
        # Detect camera perspective and entrance location
        perspective, entrance_y = detect_perspective_and_entrance(
            frame, horizontal_lines, vertical_lines, h, w
        )
        
        debug_info['perspective'] = perspective
        debug_info['entrance_y'] = entrance_y
        debug_info['entrance_detected'] = entrance_y is not None
        
        # Create zones based on detected features
        zones = create_zones_from_detection(h, w, entrance_y, perspective, 
                                           vertical_lines, horizontal_lines)
        
        # Cache the results
        CV_ZONES_CACHE[cam_id] = {
            'zones': zones,
            'debug_info': debug_info,
            'timestamp': current_time
        }
        
        return zones, debug_info
        
    except Exception as e:
        st.sidebar.warning(f"CV detection error: {str(e)}")
        return get_default_zones((h, w)), debug_info

def detect_perspective_and_entrance(frame, horizontal_lines, vertical_lines, h, w):
    """
    Detect camera perspective and entrance location
    Returns: (perspective, entrance_y_coordinate)
    """
    # Analyze brightness distribution (sky typically brighter)
    top_brightness = np.mean(frame[:int(h*0.3), :])
    bottom_brightness = np.mean(frame[int(h*0.7):, :])
    
    # Analyze color distribution (outdoor often has more color variance)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    top_saturation = np.mean(hsv[:int(h*0.3), :, 1])
    bottom_saturation = np.mean(hsv[int(h*0.7):, :, 1])
    
    # Detect entrance line (strong horizontal line indicating threshold/gate)
    entrance_y = None
    
    if horizontal_lines:
        # Group horizontal lines by y-coordinate
        line_clusters = []
        for line in horizontal_lines:
            x1, y1, x2, y2, y_avg = line
            # Only consider lines in middle 60% of frame
            if y_avg > h * 0.2 and y_avg < h * 0.8:
                # Check if line is long enough (spans at least 30% of width)
                if abs(x2 - x1) > w * 0.3:
                    line_clusters.append(y_avg)
        
        if line_clusters:
            # Find the most prominent horizontal line
            entrance_y = int(np.median(line_clusters))
    
    # Determine perspective
    if entrance_y:
        # If entrance in upper half and bottom is darker/less saturated = looking out
        if entrance_y < h * 0.5 and bottom_brightness < top_brightness:
            perspective = "inside_looking_out"
        # If entrance in lower half and top is brighter = looking in
        elif entrance_y > h * 0.5 and top_brightness > bottom_brightness:
            perspective = "outside_looking_in"
        else:
            perspective = "side_view"
    else:
        # Fallback: use brightness/saturation
        if top_brightness > bottom_brightness * 1.2:
            perspective = "inside_looking_out"
            entrance_y = int(h * 0.4)  # Assume entrance in upper-middle
        else:
            perspective = "outside_looking_in"
            entrance_y = int(h * 0.6)  # Assume entrance in lower-middle
    
    return perspective, entrance_y

def create_zones_from_detection(h, w, entrance_y, perspective, vertical_lines, horizontal_lines):
    """
    Create safety zones based on detected entrance and perspective
    """
    zones = {}
    
    if entrance_y is None:
        return get_default_zones((h, w))

    # Define gate area (±15% around entrance line)
    gate_margin = int(h * 0.15)
    gate_top = max(0, entrance_y - gate_margin)
    gate_bottom = min(h, entrance_y + gate_margin)
    
    if perspective == "inside_looking_out":
        # Camera inside, looking out
        # Safe zone: bottom (inside building)
        # Danger zone: top (outside)
        zones['safe_zone'] = {
            'polygon': Polygon([[0, gate_bottom], [w, gate_bottom], [w, h], [0, h]]),
            'type': 'safe',
            'description': 'Inside building (safe)'
        }
        zones['gate_area'] = {
            'polygon': Polygon([[0, gate_top], [w, gate_top], [w, gate_bottom], [0, gate_bottom]]),
            'type': 'gate',
            'description': 'Gate/Entrance area'
        }
        zones['danger_zone'] = {
            'polygon': Polygon([[0, 0], [w, 0], [w, gate_top], [0, gate_top]]),
            'type': 'danger',
            'description': 'Outside building (danger)'
        }
    elif perspective == "outside_looking_in":
        # Camera outside, looking in
        # Safe zone: top (inside building)
        # Danger zone: bottom (outside)
        zones['safe_zone'] = {
            'polygon': Polygon([[0, 0], [w, 0], [w, gate_top], [0, gate_top]]),
            'type': 'safe',
            'description': 'Inside building (safe)'
        }
        zones['gate_area'] = {
            'polygon': Polygon([[0, gate_top], [w, gate_top], [w, gate_bottom], [0, gate_bottom]]),
            'type': 'gate',
            'description': 'Gate/Entrance area'
        }
        zones['danger_zone'] = {
            'polygon': Polygon([[0, gate_bottom], [w, gate_bottom], [w, h], [0, h]]),
            'type': 'danger',
            'description': 'Outside building (danger)'
        }
    else:  # side_view
        # Side view: use vertical lines to detect left/right zones
        if vertical_lines and len(vertical_lines) > 2:
            # Find middle vertical line (door frame)
            mid_x = w // 2
            closest_line = min(vertical_lines, key=lambda l: abs(l[4] - mid_x))
            door_x = closest_line[4]
            
            margin = int(w * 0.15)
            zones['safe_zone'] = {
                'polygon': Polygon([[0, 0], [door_x - margin, 0], 
                                   [door_x - margin, h], [0, h]]),
                'type': 'safe',
                'description': 'Inside (safe)'
            }
            zones['gate_area'] = {
                'polygon': Polygon([[door_x - margin, 0], [door_x + margin, 0],
                                   [door_x + margin, h], [door_x - margin, h]]),
                'type': 'gate',
                'description': 'Gate area'
            }
            zones['danger_zone'] = {
                'polygon': Polygon([[door_x + margin, 0], [w, 0],
                                   [w, h], [door_x + margin, h]]),
                'type': 'danger',
                'description': 'Outside (danger)'
            }
        else:
            # Default side view split
            zones['safe_zone'] = {
                'polygon': Polygon([[0, 0], [int(w*0.35), 0], [int(w*0.35), h], [0, h]]),
                'type': 'safe',
                'description': 'Inside (safe)'
            }
            zones['gate_area'] = {
                'polygon': Polygon([[int(w*0.35), 0], [int(w*0.65), 0], 
                                   [int(w*0.65), h], [int(w*0.35), h]]),
                'type': 'gate',
                'description': 'Gate area'
            }
            zones['danger_zone'] = {
                'polygon': Polygon([[int(w*0.65), 0], [w, 0], [w, h], [int(w*0.65), h]]),
                'type': 'danger',
                'description': 'Outside (danger)'
            }
    
    return zones

def get_default_zones(frame_shape):
    """Fallback zones"""
    h, w = frame_shape[:2] if len(frame_shape) > 1 else frame_shape
    return {
        'safe_zone': {
            'polygon': Polygon([[0, int(h*0.6)], [w, int(h*0.6)], [w, h], [0, h]]),
            'type': 'safe',
            'description': 'Default safe zone'
        },
        'gate_area': {
            'polygon': Polygon([[0, int(h*0.4)], [w, int(h*0.4)], 
                               [w, int(h*0.6)], [0, int(h*0.6)]]),
            'type': 'gate',
            'description': 'Default gate area'
        },
        'danger_zone': {
            'polygon': Polygon([[0, 0], [w, 0], [w, int(h*0.4)], [0, int(h*0.4)]]),
            'type': 'danger',
            'description': 'Default danger zone'
        }
    }

def clear_temp_files():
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
                except:
                    pass
        return deleted_count
    except:
        return 0

def get_temp_folder_size():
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
        return total_size / (1024 * 1024), video_count
    except:
        return 0, 0

@st.cache_resource
def load_model():
    model_path = r"E:\Office_project\People_detection\model\yolo11n.pt"
    fallback_path = r"E:\Office_project\People_detection\model\yolov11s.pt"
    
    if os.path.exists(model_path):
        try:
            return YOLO(model_path)
        except Exception as e:
            st.error(f"Failed to load {model_path}: {str(e)}")
            return None
    
    try:
        model = YOLO(model_path)
        return model
    except Exception as e:
        st.sidebar.warning(f"Failed to download {model_path}: {str(e)}")
    
    try:
        model = YOLO(fallback_path)
        return model
    except Exception as e:
        st.error(f"Failed to load any model: {str(e)}")
        return None

def display_tracker_options():
    display_tracker = st.sidebar.radio("Display Tracker", ('Yes', 'No'))
    is_display_tracker = display_tracker == 'Yes'
    if is_display_tracker:
        tracker_type = st.sidebar.radio("Tracker", ("bytetrack.yaml", "botsort.yaml"))
        return is_display_tracker, tracker_type
    return is_display_tracker, None

def determine_person_status(centroid, zones, prev_zone=None):
    """Determine if person is in safe/danger/gate zone"""
    for zone_name, zone_info in zones.items():
        if zone_info['polygon'].contains(centroid):
            zone_type = zone_info['type']
            if zone_type == 'safe':
                status = 'safe'
            elif zone_type == 'danger':
                status = 'danger'
            else:  # gate area
                status = 'danger' if prev_zone in ['danger_zone', 'gate_area'] else 'safe'
            return zone_name, zone_type, status
    return None, 'unknown', 'unknown'

def process_detections_with_alerts(detections, cam_id, image_height, zones):
    global track_states, ALERT_LOG, PERSISTENT_ALERTS
    current_time = time.time()
    current_alerts = []
    current_frame_tracks = set()
    
    for box in detections:
        bbox = box.xyxy[0].cpu().numpy()
        height = bbox[3] - bbox[1]
        height_ratio = height / image_height
        person_class = 'child' if height_ratio < 0.6 or height < CHILD_HEIGHT_THRESHOLD else 'adult'
        
        track_id = int(box.id[0]) if box.id is not None else -1
        if track_id == -1:
            continue
            
        current_frame_tracks.add(track_id)
        centroid = Point((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
        
        prev_state = track_states.get(track_id, {})
        prev_zone = prev_state.get('zone')
        prev_status = prev_state.get('status', 'safe')
        
        current_zone, zone_type, current_status = determine_person_status(centroid, zones, prev_zone)
        
        if person_class == 'child' and current_status == 'danger':
            if track_id not in PERSISTENT_ALERTS:
                alert_msg = f"CRITICAL: Child (ID:{track_id}) in DANGER ZONE!"
                PERSISTENT_ALERTS[track_id] = {
                    'message': alert_msg,
                    'start_time': current_time,
                    'cam_id': cam_id,
                    'last_alert_time': current_time
                }
                ALERT_LOG.append(f"{time.strftime('%H:%M:%S')} - {alert_msg}")
                if len(ALERT_LOG) > 10:
                    ALERT_LOG.pop(0)
            else:
                if current_time - PERSISTENT_ALERTS[track_id]['last_alert_time'] > ALERT_COOLDOWN:
                    PERSISTENT_ALERTS[track_id]['last_alert_time'] = current_time
        else:
            if track_id in PERSISTENT_ALERTS and current_status == 'safe':
                duration = int(current_time - PERSISTENT_ALERTS[track_id]['start_time'])
                resolution_msg = f"Child (ID:{track_id}) returned to safe zone after {duration}s"
                ALERT_LOG.append(f"{time.strftime('%H:%M:%S')} - {resolution_msg}")
                del PERSISTENT_ALERTS[track_id]
        
        track_states[track_id] = {
            'zone': current_zone,
            'zone_type': zone_type,
            'class': person_class,
            'status': current_status,
            'last_seen': current_time,
            'height': height,
            'height_ratio': height_ratio,
            'alert_active': track_id in PERSISTENT_ALERTS
        }
    
    for child_id, alert_info in PERSISTENT_ALERTS.items():
        if child_id in current_frame_tracks:
            current_alerts.append(alert_info['message'])
        else:
            current_alerts.append(f"Child (ID:{child_id}) LOST FROM VIEW!")
    
    tracks_to_remove = []
    for tid, state in track_states.items():
        if current_time - state.get('last_seen', 0) > 5:
            tracks_to_remove.append(tid)
    
    for tid in tracks_to_remove:
        if tid in PERSISTENT_ALERTS:
            del PERSISTENT_ALERTS[tid]
        del track_states[tid]
    
    return current_alerts

def draw_zones(frame, zones, alpha=0.25):
    """Draw CV-detected zones"""
    overlay = frame.copy()
    
    for zone_name, zone_info in zones.items():
        poly = zone_info['polygon']
        zone_type = zone_info['type']
        points = np.array(poly.exterior.coords, dtype=np.int32)
        
        if zone_type == 'safe':
            color = (0, 255, 0)
        elif zone_type == 'danger':
            color = (0, 0, 255)
        else:
            color = (255, 255, 0)
        
        cv2.polylines(overlay, [points], True, color, 3)
        cv2.fillPoly(overlay, [points], color)
        
        centroid = poly.centroid
        label = zone_name.replace('_', ' ').title()
        cv2.putText(overlay, label, (int(centroid.x) - 50, int(centroid.y)),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    return frame

def process_stream(source, conf, model, is_display_tracker, tracker, frame_queue, stop_event, 
                   cam_id, show_zones, video_writer_queue, is_video, use_cv_zones, zones_init_queue):
    if not model:
        return
    
    vid_cap = cv2.VideoCapture(source)
    if not vid_cap.isOpened():
        print(f"Failed to open source: {source}")
        return
    
    # Optimize capture settings
    if not is_video:
        vid_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        vid_cap.set(cv2.CAP_PROP_FPS, 15)
    
    video_writer = None
    if video_writer_queue is not None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(OUTPUT_DIR, f"cam{cam_id}_{timestamp}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = 15
        frame_size = (640, 480)
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, frame_size)
        video_writer_queue.put(output_path)
    
    zones = None
    debug_info = None
    frames_processed = 0
    
    while not stop_event.is_set():
        success, image = vid_cap.read()
        if not success:
            if is_video:
                vid_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            else:
                break
        
        # Resize for processing
        image = cv2.resize(image, (640, 480))
        
        # CV zone detection on first frame or refresh
        if use_cv_zones and (zones is None or frames_processed % 1800 == 0):
            if cam_id not in CV_ZONES_CACHE or frames_processed == 0:
                zones, debug_info = detect_entrance_with_cv(image, cam_id)
                if zones_init_queue is not None and frames_processed == 0:
                    zones_init_queue.put({'zones': zones, 'debug': debug_info})
            else:
                zones = CV_ZONES_CACHE[cam_id]['zones']
                debug_info = CV_ZONES_CACHE[cam_id]['debug_info']
        
        if zones is None:
            zones = get_default_zones(image.shape)
        
        frames_processed += 1
        
        if is_display_tracker:
            res = model.track(image, conf=conf, persist=True, tracker=tracker, classes=[0])
        else:
            res = model.predict(image, conf=conf, classes=[0])
        
        detections = res[0].boxes
        current_alerts = process_detections_with_alerts(detections, cam_id, image.shape[0], zones)
        
        res_plotted = image.copy()
        if show_zones:
            res_plotted = draw_zones(res_plotted, zones)
        
        for box in detections:
            bbox = box.xyxy[0].cpu().numpy()
            track_id = int(box.id[0]) if box.id is not None else -1
            
            if track_id in track_states:
                state = track_states[track_id]
                
                if state['class'] == 'child':
                    box_color = (0, 0, 255) if state['status'] == 'danger' else (0, 255, 0)
                    thickness = 4 if state['status'] == 'danger' else 3
                else:
                    box_color = (255, 255, 0)
                    thickness = 2
                
                cv2.rectangle(res_plotted, 
                            (int(bbox[0]), int(bbox[1])), 
                            (int(bbox[2]), int(bbox[3])), 
                            box_color, thickness)
                
                status_emoji = "" if state['status'] == 'danger' else ""
                label = f"{status_emoji} ID:{track_id} {state['class'].upper()}"
                
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(res_plotted,
                            (int(bbox[0]), int(bbox[1] - label_size[1] - 10)),
                            (int(bbox[0] + label_size[0]), int(bbox[1])),
                            box_color, -1)
                
                cv2.putText(res_plotted, label, 
                          (int(bbox[0]), int(bbox[1] - 5)), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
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
        
        # Non-blocking queue operation
        try:
            if not frame_queue.full():
                frame_queue.put_nowait(res_plotted)
        except queue.Full:
            pass
        
        if video_writer is not None:
            video_writer.write(res_plotted)
        
        time.sleep(0.05)
    
    vid_cap.release()
    if video_writer is not None:
        video_writer.release()

def cleanup_resources():
    """Clean up resources when stopping detection"""
    global track_states, ALERT_LOG, PERSISTENT_ALERTS, CV_ZONES_CACHE
    
    try:
        track_states.clear()
        ALERT_LOG.clear()
        PERSISTENT_ALERTS.clear()
        CV_ZONES_CACHE.clear()
        gc.collect()
    except Exception as e:
        st.sidebar.warning(f"Cleanup warning: {str(e)}")

def main():
    try:
        st.set_page_config(
            page_title="CV Child Safety Monitor", 
            layout="wide",
            initial_sidebar_state="expanded"
        )
    except Exception:
        pass
    
    st.title("🎯 CV-Based Child Gate Crossing Detection")
    
    st.sidebar.header("ℹ️ System Info")
    st.sidebar.info("✅ Using Computer Vision entrance detection\n✅ Edge detection + Line detection\n✅ Automatic perspective detection")

    model = load_model()
    if not model:
        return

    st.sidebar.header("📹 Input Configuration")
    input_mode = st.sidebar.radio("Input Mode", ("RTSP", "Upload Videos"))

    sources = []
    is_video_mode = input_mode == "Upload Videos"
    temp_paths = []
    
    st.sidebar.header("💾 Storage Settings")
    save_location = st.sidebar.radio("Save Uploaded Videos To:", 
                                     ("Temp Folder (Auto-cleanup)", "Working Directory"))
    use_temp = save_location == "Temp Folder (Auto-cleanup)"
    
    if is_video_mode:
        uploaded_videos = st.sidebar.file_uploader("Upload Videos", accept_multiple_files=True, 
                                                   type=['mp4', 'avi', 'mov'])
        if uploaded_videos:
            for idx, video in enumerate(uploaded_videos):
                if use_temp:
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp:
                        tmp.write(video.read())
                        temp_paths.append(tmp.name)
                else:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    save_path = os.path.join(OUTPUT_DIR, f"uploaded_{timestamp}_{idx}_{video.name}")
                    with open(save_path, 'wb') as f:
                        f.write(video.read())
                    temp_paths.append(save_path)
            sources = temp_paths
    else:
        rtsp_inputs = st.sidebar.text_input("RTSP URLs (comma-separated)", 
                                          "rtsp://admin:Admin@123@192.168.1.2:554/stream1")
        sources = [url.strip() for url in rtsp_inputs.split(",") if url.strip()]

    st.sidebar.header("⚙️ Detection Settings")
    conf = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.01)
    
    global CHILD_HEIGHT_THRESHOLD
    CHILD_HEIGHT_THRESHOLD = st.sidebar.slider("Child Height Threshold (pixels)", 100, 400, 200, 10)
    
    use_cv_zones = st.sidebar.checkbox("🎯 Use CV Zone Detection", value=True)
    show_zones = st.sidebar.checkbox("Show Safety Zones", value=True)
    
    is_display_tracker, tracker = display_tracker_options()
    
    st.sidebar.header("🗑️ Cleanup Options")
    temp_size_mb, temp_count = get_temp_folder_size()
    st.sidebar.info(f"Temp: {temp_count} files ({temp_size_mb:.2f} MB)")
    
    if st.sidebar.button("🧹 Clear Temp", use_container_width=True):
        deleted = clear_temp_files()
        st.sidebar.success(f"✅ Deleted {deleted} files!")
        st.rerun()
    
    st.sidebar.info(f"📁 Output: `{os.path.basename(OUTPUT_DIR)}`")

    # Initialize session state
    if "detection_running" not in st.session_state:
        st.session_state.detection_running = False
        st.session_state.threads = []
        st.session_state.stop_events = []
        st.session_state.frame_queues = []
        st.session_state.video_writer_queues = []
        st.session_state.zones_init_queues = []
        st.session_state.st_frames = []
        st.session_state.columns = []
        st.session_state.temp_paths = []
        st.session_state.zone_info = []

    # Alert log display
    if ALERT_LOG:
        st.sidebar.header("📋 Alert Log")
        for log_entry in reversed(ALERT_LOG[-5:]):
            st.sidebar.text(log_entry)

    st.sidebar.header("🎮 Controls")
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        start_button = st.button("▶️ Start", disabled=st.session_state.detection_running, use_container_width=True)
    with col2:
        stop_button = st.button("⏹️ Stop", disabled=not st.session_state.detection_running, use_container_width=True)

    if start_button and not st.session_state.detection_running:
        if not sources:
            st.sidebar.error("Please provide inputs")
        else:
            with st.spinner("🚀 Starting detection system..."):
                st.session_state.detection_running = True
                st.session_state.use_temp_storage = use_temp
                if is_video_mode:
                    st.session_state.temp_paths = temp_paths

                cleanup_resources()

                st.session_state.columns = st.columns(len(sources))
                st.session_state.threads = []
                st.session_state.stop_events = []
                st.session_state.frame_queues = []
                st.session_state.video_writer_queues = []
                st.session_state.zones_init_queues = []
                st.session_state.st_frames = []
                st.session_state.zone_info = []

                for i, (col, source) in enumerate(zip(st.session_state.columns, sources)):
                    with col:
                        st.subheader(f"📹 Camera {i+1}")
                        if use_cv_zones:
                            st.caption("🎯 Analyzing entrance with CV...")
                        st_frame = st.empty()
                        st.session_state.st_frames.append(st_frame)
                    
                    stop_event = threading.Event()
                    st.session_state.stop_events.append(stop_event)
                    frame_queue = queue.Queue(maxsize=2)
                    st.session_state.frame_queues.append(frame_queue)
                    video_writer_queue = queue.Queue(maxsize=1)
                    st.session_state.video_writer_queues.append(video_writer_queue)
                    zones_init_queue = queue.Queue(maxsize=1)
                    st.session_state.zones_init_queues.append(zones_init_queue)
                    
                    thread = threading.Thread(target=process_stream, 
                                            args=(source, conf, model, is_display_tracker, tracker, 
                                                  frame_queue, stop_event, i, show_zones, 
                                                  video_writer_queue, is_video_mode, use_cv_zones, zones_init_queue))
                    thread.daemon = True
                    st.session_state.threads.append(thread)
                    thread.start()
                
                time.sleep(1)
            
            st.sidebar.success("✅ Detection started!")
            st.rerun()

    if stop_button and st.session_state.detection_running:
        st.session_state.detection_running = False
        
        for stop_event in st.session_state.stop_events:
            stop_event.set()
        
        for thread in st.session_state.threads:
            if thread.is_alive():
                thread.join(timeout=2.0)
        
        output_videos = []
        for vw_queue in st.session_state.video_writer_queues:
            if not vw_queue.empty():
                output_videos.append(vw_queue.get())
        
        use_temp_flag = st.session_state.get('use_temp_storage', True)
        for path in st.session_state.temp_paths:
            if os.path.exists(path):
                try:
                    if use_temp_flag and tempfile.gettempdir() in path:
                        os.unlink(path)
                except Exception as e:
                    st.sidebar.warning(f"Could not delete: {os.path.basename(path)}")
        
        # Reset session state
        st.session_state.temp_paths = []
        st.session_state.threads = []
        st.session_state.stop_events = []
        st.session_state.frame_queues = []
        st.session_state.video_writer_queues = []
        st.session_state.zones_init_queues = []
        st.session_state.st_frames = []
        st.session_state.columns = []
        st.session_state.zone_info = []
        
        cleanup_resources()
        
        st.sidebar.success("✅ Detection stopped!")
        if output_videos:
            st.sidebar.success(f"🎥 Saved {len(output_videos)} video(s):")
            for video_path in output_videos:
                file_size = os.path.getsize(video_path) / (1024 * 1024)
                st.sidebar.info(f"📁 {os.path.basename(video_path)}\n({file_size:.2f} MB)")
        
        time.sleep(0.5)
        st.rerun()

    if st.session_state.detection_running:
        # Display zone detection info
        if use_cv_zones and st.session_state.zones_init_queues:
            zone_info_container = st.container()
            with zone_info_container:
                cols = st.columns(len(st.session_state.zones_init_queues))
                for idx, (col, zone_queue) in enumerate(zip(cols, st.session_state.zones_init_queues)):
                    if not zone_queue.empty() and idx >= len(st.session_state.zone_info):
                        zone_data = zone_queue.get()
                        st.session_state.zone_info.append(zone_data)
                    
                    if idx < len(st.session_state.zone_info):
                        zone_data = st.session_state.zone_info[idx]
                        debug = zone_data.get('debug', {})
                        with col:
                            st.info(f"**Camera {idx+1} CV Analysis:**\n"
                                   f"📐 Perspective: `{debug.get('perspective', 'unknown')}`\n"
                                   f"🚪 Entrance: `{'Detected' if debug.get('entrance_detected') else 'Default'}`\n"
                                   f"📏 Lines: H:{debug.get('lines', {}).get('horizontal', 0)} "
                                   f"V:{debug.get('lines', {}).get('vertical', 0)}")
        
        # Display active alerts
        if PERSISTENT_ALERTS:
            alert_container = st.container()
            with alert_container:
                st.error("🚨 ACTIVE ALERTS")
                for child_id, alert_info in PERSISTENT_ALERTS.items():
                    duration = int(time.time() - alert_info['start_time'])
                    st.warning(f"{alert_info['message']} (Duration: {duration}s)")
        
        # Display video frames
        for i in range(len(st.session_state.st_frames)):
            if i < len(st.session_state.frame_queues):
                frame_queue = st.session_state.frame_queues[i]
                st_frame = st.session_state.st_frames[i]
                try:
                    if not frame_queue.empty():
                        res_plotted = frame_queue.get_nowait()
                        st_frame.image(res_plotted, channels="BGR", use_container_width=True)
                except queue.Empty:
                    pass
        
        time.sleep(0.1)
        st.rerun()

if __name__ == "__main__":
    main()
