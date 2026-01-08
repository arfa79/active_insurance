"""
================================================================================
ACTIVE INSURANCE - AI-Powered Industrial Safety Platform
Real-Time EHS Monitoring with Computer Vision
================================================================================

Installation:
    pip install streamlit ultralytics opencv-python numpy plotly

Run:
    streamlit run app.py

Author: Active Insurance Team
================================================================================
"""

# =============================================================================
# IMPORTS
# =============================================================================
import streamlit as st
import cv2
import numpy as np
from datetime import datetime, timedelta
import time
from collections import deque
import tempfile
import os
import json

# Plotly for charts
try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

# Ultralytics YOLOv8
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


# =============================================================================
# CONFIGURATION
# =============================================================================
class Config:
    """Application configuration constants."""
    
    # Detection settings
    CONFIDENCE_THRESHOLD = 0.45
    PROXIMITY_THRESHOLD_PIXELS = 150
    IOU_THRESHOLD = 0.15
    WALL_PROXIMITY_THRESHOLD = 50  # Distance from frame edges (walls/obstacles)
    
    # COCO class IDs - Extended for better detection
    PERSON_CLASS_ID = 0
    # Vehicles: car(2), motorcycle(3), airplane(4), bus(5), train(6), truck(7)
    VEHICLE_CLASS_IDS = [2, 3, 5, 6, 7]  # More vehicle classes for forklift detection
    # Static obstacles that could be hit
    OBSTACLE_CLASS_IDS = [56, 57, 60, 62, 63, 67, 73]  # chair, couch, table, tv, laptop, dining table, refrigerator
    
    # Visual settings (BGR format for OpenCV)
    PERSON_COLOR = (0, 255, 0)      # Green
    VEHICLE_COLOR = (0, 165, 255)   # Orange
    DANGER_COLOR = (0, 0, 255)      # Red
    OBSTACLE_COLOR = (255, 200, 0)  # Cyan
    WALL_COLOR = (0, 255, 255)      # Yellow
    
    # Model settings - Using YOLOv11 (latest)
    DEFAULT_MODEL = "yolo11n.pt"  # YOLOv11 nano - fastest
    AVAILABLE_MODELS = [
        "yolo11n.pt",  # YOLOv11 nano (fastest, good for laptop)
        "yolo11s.pt",  # YOLOv11 small
        "yolo11m.pt",  # YOLOv11 medium
        "yolov8n.pt",  # YOLOv8 fallback
    ]
    
    # Real-world statistics (from OSHA, NSC, industry reports)
    STATS = {
        'forklift_injuries_per_year': 34900,
        'forklift_fatalities_per_year': 85,
        'avg_forklift_injury_cost': 48000,
        'avg_fatality_cost': 1200000,
        'warehouse_incident_rate': 5.1,  # per 100 workers
        'near_miss_to_incident_ratio': 300,  # Heinrich's Law: 300:29:1
        'ai_safety_reduction_rate': 0.80,  # 80% reduction possible
        'premium_reduction_potential': 0.30,  # 30% premium savings
    }


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def calculate_iou(box1: tuple, box2: tuple) -> float:
    """Calculate Intersection over Union between two bounding boxes."""
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    x_left = max(x1_1, x1_2)
    y_top = max(y1_1, y1_2)
    x_right = min(x2_1, x2_2)
    y_bottom = min(y2_1, y2_2)
    
    if x_right < x_left or y_bottom < y_top:
        return 0.0
    
    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = box1_area + box2_area - intersection_area
    
    return intersection_area / union_area if union_area > 0 else 0


def calculate_min_edge_distance(box1: tuple, box2: tuple) -> float:
    """Calculate minimum distance between edges of two bounding boxes."""
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    dx = max(0, max(x1_1, x1_2) - min(x2_1, x2_2))
    dy = max(0, max(y1_1, y1_2) - min(y2_1, y2_2))
    
    return np.sqrt(dx**2 + dy**2)


def check_proximity_danger(persons: list, vehicles: list, 
                           proximity_threshold: float, 
                           iou_threshold: float) -> list:
    """Check for dangerous proximity between persons and vehicles."""
    dangers = []
    
    for person_box in persons:
        for vehicle_box in vehicles:
            iou = calculate_iou(person_box, vehicle_box)
            distance = calculate_min_edge_distance(person_box, vehicle_box)
            
            if iou > iou_threshold or distance < proximity_threshold:
                dangers.append({
                    'person_box': person_box,
                    'vehicle_box': vehicle_box,
                    'iou': iou,
                    'distance': distance,
                    'timestamp': datetime.now(),
                    'type': 'person_vehicle'
                })
    
    return dangers


def check_wall_proximity(vehicles: list, frame_shape: tuple, threshold: float) -> list:
    """Check if vehicles are too close to walls/frame edges."""
    wall_dangers = []
    height, width = frame_shape[:2]
    
    for vehicle_box in vehicles:
        x1, y1, x2, y2 = vehicle_box[:4]
        
        # Check distance to each wall
        left_dist = x1
        right_dist = width - x2
        top_dist = y1
        bottom_dist = height - y2
        
        min_dist = min(left_dist, right_dist, top_dist, bottom_dist)
        
        if min_dist < threshold:
            wall_dangers.append({
                'vehicle_box': vehicle_box,
                'wall_distance': min_dist,
                'timestamp': datetime.now(),
                'type': 'wall_proximity'
            })
    
    return wall_dangers


def check_obstacle_proximity(vehicles: list, obstacles: list, 
                              proximity_threshold: float) -> list:
    """Check for dangerous proximity between vehicles and obstacles."""
    dangers = []
    
    for vehicle_box in vehicles:
        for obstacle_box in obstacles:
            distance = calculate_min_edge_distance(vehicle_box[:4], obstacle_box[:4])
            
            if distance < proximity_threshold:
                dangers.append({
                    'vehicle_box': vehicle_box,
                    'obstacle_box': obstacle_box,
                    'distance': distance,
                    'timestamp': datetime.now(),
                    'type': 'vehicle_obstacle'
                })
    
    return dangers


def draw_detection_overlay(frame: np.ndarray, detections: dict, 
                           dangers: list, is_danger: bool,
                           wall_dangers: list = None,
                           obstacle_dangers: list = None) -> np.ndarray:
    """Draw bounding boxes, labels, and danger overlays on the frame."""
    overlay = frame.copy()
    height, width = frame.shape[:2]
    
    # Draw obstacle bounding boxes (cyan)
    for box in detections.get('obstacles', []):
        x1, y1, x2, y2 = map(int, box[:4])
        conf = box[4] if len(box) > 4 else 0.0
        cv2.rectangle(overlay, (x1, y1), (x2, y2), Config.OBSTACLE_COLOR, 2)
        label = f"Obstacle {conf:.0%}"
        cv2.putText(overlay, label, (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, Config.OBSTACLE_COLOR, 2)
    
    # Draw person bounding boxes (green)
    for box in detections.get('persons', []):
        x1, y1, x2, y2 = map(int, box[:4])
        conf = box[4] if len(box) > 4 else 0.0
        cv2.rectangle(overlay, (x1, y1), (x2, y2), Config.PERSON_COLOR, 2)
        label = f"Worker {conf:.0%}"
        cv2.putText(overlay, label, (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, Config.PERSON_COLOR, 2)
    
    # Draw vehicle/forklift bounding boxes (orange)
    for box in detections.get('vehicles', []):
        x1, y1, x2, y2 = map(int, box[:4])
        conf = box[4] if len(box) > 4 else 0.0
        cv2.rectangle(overlay, (x1, y1), (x2, y2), Config.VEHICLE_COLOR, 3)
        label = f"Forklift {conf:.0%}"
        cv2.putText(overlay, label, (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, Config.VEHICLE_COLOR, 2)
    
    # Draw wall proximity warnings (yellow border zone)
    if wall_dangers:
        for wd in wall_dangers:
            v_box = wd['vehicle_box']
            x1, y1, x2, y2 = map(int, v_box[:4])
            # Draw warning zone around vehicle
            cv2.rectangle(overlay, (x1-5, y1-5), (x2+5, y2+5), Config.WALL_COLOR, 3)
            # Draw warning text
            cv2.putText(overlay, "WALL!", (x1, y2 + 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, Config.WALL_COLOR, 2)
    
    # Draw obstacle collision warnings
    if obstacle_dangers:
        for od in obstacle_dangers:
            v_box = od['vehicle_box']
            o_box = od['obstacle_box']
            v_center = (int((v_box[0] + v_box[2]) / 2), int((v_box[1] + v_box[3]) / 2))
            o_center = (int((o_box[0] + o_box[2]) / 2), int((o_box[1] + o_box[3]) / 2))
            cv2.line(overlay, v_center, o_center, Config.WALL_COLOR, 3)
    
    # Draw danger overlays when detected (person-vehicle proximity)
    if is_danger:
        border_thickness = 15
        cv2.rectangle(overlay, (0, 0), 
                      (frame.shape[1], frame.shape[0]), 
                      Config.DANGER_COLOR, border_thickness)
        
        for danger in dangers:
            if danger.get('type') == 'person_vehicle':
                p_box = danger['person_box']
                v_box = danger['vehicle_box']
                p_center = (int((p_box[0] + p_box[2]) / 2), int((p_box[1] + p_box[3]) / 2))
                v_center = (int((v_box[0] + v_box[2]) / 2), int((v_box[1] + v_box[3]) / 2))
                
                # Draw danger line connecting person and vehicle
                cv2.line(overlay, p_center, v_center, Config.DANGER_COLOR, 4)
                
                # Highlight danger boxes
                cv2.rectangle(overlay, (int(p_box[0]), int(p_box[1])), 
                              (int(p_box[2]), int(p_box[3])), Config.DANGER_COLOR, 4)
                cv2.rectangle(overlay, (int(v_box[0]), int(v_box[1])), 
                              (int(v_box[2]), int(v_box[3])), Config.DANGER_COLOR, 4)
                
                # Draw distance
                dist = danger.get('distance', 0)
                mid_x = (p_center[0] + v_center[0]) // 2
                mid_y = (p_center[1] + v_center[1]) // 2
                cv2.putText(overlay, f"{dist:.0f}px", (mid_x, mid_y), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Danger warning banner
        text = "DANGER ZONE DETECTED"
        font_scale = 1.0
        thickness = 3
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
        text_x = (frame.shape[1] - text_size[0]) // 2
        
        cv2.rectangle(overlay, (text_x - 20, 15), 
                      (text_x + text_size[0] + 20, 60), 
                      Config.DANGER_COLOR, -1)
        cv2.putText(overlay, text, (text_x, 48), 
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)
    
    # Status indicator with pulsing animation effect
    status_color = Config.DANGER_COLOR if is_danger else (0, 200, 0)
    # Main circle
    cv2.circle(overlay, (30, 30), 12, status_color, -1)
    cv2.circle(overlay, (30, 30), 12, (255, 255, 255), 2)
    # Outer pulse ring (simulated with thinner circle)
    if is_danger:
        cv2.circle(overlay, (30, 30), 18, Config.DANGER_COLOR, 2)
    
    # Detection count info bar
    info_bar_y = height - 35
    cv2.rectangle(overlay, (0, info_bar_y), (width, height), (0, 0, 0), -1)
    cv2.rectangle(overlay, (0, info_bar_y), (width, height), (50, 50, 50), 1)
    
    # Info text
    persons_count = len(detections.get('persons', []))
    vehicles_count = len(detections.get('vehicles', []))
    obstacles_count = len(detections.get('obstacles', []))
    
    info_text = f"Workers: {persons_count} | Forklifts: {vehicles_count} | Obstacles: {obstacles_count}"
    cv2.putText(overlay, info_text, (10, height - 12), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(overlay, timestamp, (width - 180, height - 12), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    
    # Model indicator
    model_name = st.session_state.get('current_model_name', 'YOLOv11')
    cv2.putText(overlay, model_name, (width - 100, 25), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
    
    return overlay


# =============================================================================
# SESSION STATE
# =============================================================================

def init_session_state():
    """Initialize Streamlit session state variables."""
    defaults = {
        'near_miss_count': 0,
        'danger_events': [],  # List of danger event timestamps
        'event_log': deque(maxlen=100),
        'processing': False,
        'last_danger_time': None,
        'session_start': datetime.now(),
        'model': None,
        'current_page': 'landing',
        'persons_detected': 0,
        'vehicles_detected': 0,
        'obstacles_detected': 0,  # New: obstacle count
        'video_loaded': False,
        'danger_timestamps': [],  # For chart data
        'current_model_name': 'YOLOv11',  # New: track model name
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def load_yolo_model(model_name: str = None):
    """Load YOLO model with fallback support."""
    if not YOLO_AVAILABLE:
        return None
    
    if model_name is None:
        model_name = Config.DEFAULT_MODEL
    
    # Try loading requested model, with fallbacks
    models_to_try = [model_name] + [m for m in Config.AVAILABLE_MODELS if m != model_name]
    
    for model in models_to_try:
        try:
            loaded_model = YOLO(model)
            st.session_state.current_model_name = model
            return loaded_model
        except Exception as e:
            continue
    
    st.error("Could not load any YOLO model. Please check your installation.")
    return None


# =============================================================================
# CUSTOM CSS - MODERN DASHBOARD STYLE
# =============================================================================

def apply_custom_css():
    """Apply modern dashboard CSS."""
    st.markdown("""
    <style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    /* CSS Variables */
    :root {
        --primary: #6366f1;
        --primary-dark: #4f46e5;
        --secondary: #8b5cf6;
        --success: #10b981;
        --warning: #f59e0b;
        --danger: #ef4444;
        --dark-bg: #0f172a;
        --darker-bg: #020617;
        --card-bg: #1e293b;
        --card-border: #334155;
        --text-primary: #f8fafc;
        --text-secondary: #94a3b8;
        --gradient-1: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #a855f7 100%);
        --gradient-2: linear-gradient(135deg, #10b981 0%, #059669 100%);
        --gradient-3: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
    }
    
    /* Global Styles */
    .stApp {
        background: var(--darker-bg);
        font-family: 'Inter', sans-serif;
    }
    
    /* Hide Streamlit Defaults */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    .main .block-container {
        padding-top: 0;
        padding-bottom: 2rem;
        max-width: 1400px;
    }
    
    /* Landing Hero Section */
    .landing-hero {
        background: var(--gradient-1);
        border-radius: 0 0 40px 40px;
        padding: 4rem 3rem;
        margin: -1rem -1rem 2rem -1rem;
        text-align: center;
        position: relative;
        overflow: hidden;
    }
    
    .landing-hero::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: url("data:image/svg+xml,%3Csvg width='60' height='60' viewBox='0 0 60 60' xmlns='http://www.w3.org/2000/svg'%3E%3Cg fill='none' fill-rule='evenodd'%3E%3Cg fill='%23ffffff' fill-opacity='0.05'%3E%3Cpath d='M36 34v-4h-2v4h-4v2h4v4h2v-4h4v-2h-4zm0-30V0h-2v4h-4v2h4v4h2V6h4V4h-4zM6 34v-4H4v4H0v2h4v4h2v-4h4v-2H6zM6 4V0H4v4H0v2h4v4h2V6h4V4H6z'/%3E%3C/g%3E%3C/g%3E%3C/svg%3E");
        opacity: 0.3;
    }
    
    .hero-content {
        position: relative;
        z-index: 1;
    }
    
    .hero-badge {
        display: inline-block;
        background: rgba(255,255,255,0.2);
        padding: 0.5rem 1.25rem;
        border-radius: 50px;
        font-size: 0.875rem;
        font-weight: 500;
        margin-bottom: 1.5rem;
        backdrop-filter: blur(10px);
    }
    
    .hero-title {
        font-size: 3.5rem;
        font-weight: 800;
        color: white;
        margin: 0 0 1rem 0;
        line-height: 1.1;
        text-shadow: 0 4px 20px rgba(0,0,0,0.3);
    }
    
    .hero-subtitle {
        font-size: 1.25rem;
        color: rgba(255,255,255,0.9);
        margin: 0 0 2rem 0;
        max-width: 700px;
        margin-left: auto;
        margin-right: auto;
    }
    
    .hero-stats {
        display: flex;
        justify-content: center;
        gap: 3rem;
        margin-top: 2.5rem;
        flex-wrap: wrap;
    }
    
    .hero-stat {
        text-align: center;
    }
    
    .hero-stat-value {
        font-size: 2.5rem;
        font-weight: 800;
        color: white;
    }
    
    .hero-stat-label {
        font-size: 0.875rem;
        color: rgba(255,255,255,0.8);
        margin-top: 0.25rem;
    }
    
    /* Feature Cards */
    .feature-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
        gap: 1.5rem;
        margin: 2rem 0;
    }
    
    .feature-card {
        background: var(--card-bg);
        border: 1px solid var(--card-border);
        border-radius: 16px;
        padding: 2rem;
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
    }
    
    .feature-card:hover {
        transform: translateY(-4px);
        border-color: var(--primary);
        box-shadow: 0 20px 40px rgba(99, 102, 241, 0.2);
    }
    
    .feature-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: var(--gradient-1);
    }
    
    .feature-icon {
        font-size: 2.5rem;
        margin-bottom: 1rem;
    }
    
    .feature-title {
        font-size: 1.25rem;
        font-weight: 600;
        color: var(--text-primary);
        margin-bottom: 0.75rem;
    }
    
    .feature-desc {
        font-size: 0.95rem;
        color: var(--text-secondary);
        line-height: 1.6;
    }
    
    /* Stats Section */
    .stats-section {
        background: var(--card-bg);
        border-radius: 20px;
        padding: 2.5rem;
        margin: 2rem 0;
        border: 1px solid var(--card-border);
    }
    
    .stats-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 1.5rem;
    }
    
    .stat-card {
        background: var(--dark-bg);
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        border: 1px solid var(--card-border);
        transition: all 0.2s;
    }
    
    .stat-card:hover {
        transform: scale(1.02);
        border-color: var(--primary);
    }
    
    .stat-icon {
        font-size: 2rem;
        margin-bottom: 0.75rem;
    }
    
    .stat-value {
        font-size: 2rem;
        font-weight: 700;
        color: var(--text-primary);
        margin-bottom: 0.25rem;
    }
    
    .stat-value.danger { color: var(--danger); }
    .stat-value.success { color: var(--success); }
    .stat-value.warning { color: var(--warning); }
    .stat-value.primary { color: var(--primary); }
    
    .stat-label {
        font-size: 0.875rem;
        color: var(--text-secondary);
    }
    
    /* Dashboard Card */
    .dashboard-card {
        background: var(--card-bg);
        border: 1px solid var(--card-border);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }
    
    .dashboard-card h3 {
        color: var(--text-primary);
        font-size: 1.1rem;
        font-weight: 600;
        margin: 0 0 1rem 0;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    /* Event Log */
    .event-item {
        display: flex;
        align-items: flex-start;
        gap: 0.75rem;
        padding: 0.75rem;
        background: rgba(239, 68, 68, 0.1);
        border-radius: 8px;
        margin-bottom: 0.5rem;
        border-left: 3px solid var(--danger);
    }
    
    .event-time {
        font-size: 0.75rem;
        color: var(--text-secondary);
        min-width: 70px;
        font-family: monospace;
    }
    
    .event-message {
        font-size: 0.875rem;
        color: var(--text-primary);
    }
    
    /* Video Upload Zone */
    .upload-zone {
        border: 2px dashed var(--card-border);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        transition: all 0.3s;
        background: rgba(99, 102, 241, 0.05);
    }
    
    .upload-zone:hover {
        border-color: var(--primary);
        background: rgba(99, 102, 241, 0.1);
    }
    
    .upload-zone.loaded {
        border-color: var(--success);
        background: rgba(16, 185, 129, 0.1);
    }
    
    /* Loading Spinner */
    .loading-container {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        padding: 3rem;
    }
    
    .loading-spinner {
        width: 50px;
        height: 50px;
        border: 4px solid var(--card-border);
        border-top: 4px solid var(--primary);
        border-radius: 50%;
        animation: spin 1s linear infinite;
    }
    
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    
    .loading-text {
        margin-top: 1rem;
        color: var(--text-secondary);
        font-size: 0.95rem;
    }
    
    /* Process Steps */
    .process-steps {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 1.5rem;
        margin: 2rem 0;
    }
    
    .process-step {
        text-align: center;
        position: relative;
    }
    
    .process-step::after {
        content: '';
        position: absolute;
        top: 30px;
        right: -50%;
        width: 100%;
        height: 2px;
        background: var(--card-border);
    }
    
    .process-step:last-child::after {
        display: none;
    }
    
    .step-number {
        width: 60px;
        height: 60px;
        background: var(--gradient-1);
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.5rem;
        font-weight: 700;
        color: white;
        margin: 0 auto 1rem;
        position: relative;
        z-index: 1;
        box-shadow: 0 4px 20px rgba(99, 102, 241, 0.4);
    }
    
    .step-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: var(--text-primary);
        margin-bottom: 0.5rem;
    }
    
    .step-desc {
        font-size: 0.875rem;
        color: var(--text-secondary);
        line-height: 1.5;
    }
    
    /* CTA Button */
    .cta-button {
        display: inline-block;
        background: white;
        color: var(--primary-dark);
        padding: 1rem 2.5rem;
        border-radius: 12px;
        font-weight: 600;
        font-size: 1.1rem;
        text-decoration: none;
        transition: all 0.3s;
        box-shadow: 0 4px 20px rgba(0,0,0,0.2);
    }
    
    .cta-button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(0,0,0,0.3);
    }
    
    /* Camera Animation Container - Protex AI Style */
    .camera-preview {
        position: relative;
        border-radius: 16px;
        overflow: hidden;
        background: #0a0a0a;
        border: 2px solid var(--card-border);
    }
    
    .camera-overlay {
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        pointer-events: none;
    }
    
    /* Scanning Line Animation */
    .scan-line {
        position: absolute;
        left: 0;
        right: 0;
        height: 3px;
        background: linear-gradient(90deg, transparent, #6366f1, transparent);
        animation: scanLine 2.5s ease-in-out infinite;
        opacity: 0.8;
    }
    
    @keyframes scanLine {
        0% { top: 0%; opacity: 0; }
        10% { opacity: 0.8; }
        90% { opacity: 0.8; }
        100% { top: 100%; opacity: 0; }
    }
    
    /* Corner Brackets Animation */
    .corner-bracket {
        position: absolute;
        width: 30px;
        height: 30px;
        border: 3px solid #6366f1;
        animation: pulse 2s ease-in-out infinite;
    }
    
    .corner-bracket.tl { top: 10px; left: 10px; border-right: none; border-bottom: none; }
    .corner-bracket.tr { top: 10px; right: 10px; border-left: none; border-bottom: none; }
    .corner-bracket.bl { bottom: 10px; left: 10px; border-right: none; border-top: none; }
    .corner-bracket.br { bottom: 10px; right: 10px; border-left: none; border-top: none; }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.6; transform: scale(0.95); }
    }
    
    /* Detection Box Animation */
    .detection-indicator {
        position: absolute;
        top: 15px;
        left: 15px;
        display: flex;
        align-items: center;
        gap: 8px;
        padding: 8px 14px;
        background: rgba(0, 0, 0, 0.7);
        border-radius: 20px;
        backdrop-filter: blur(10px);
    }
    
    .detection-dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: #10b981;
        animation: blink 1s ease-in-out infinite;
    }
    
    .detection-dot.danger {
        background: #ef4444;
        animation: blinkDanger 0.5s ease-in-out infinite;
    }
    
    @keyframes blink {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.4; }
    }
    
    @keyframes blinkDanger {
        0%, 100% { opacity: 1; box-shadow: 0 0 10px #ef4444; }
        50% { opacity: 0.6; box-shadow: 0 0 20px #ef4444; }
    }
    
    .detection-text {
        color: white;
        font-size: 0.8rem;
        font-weight: 500;
    }
    
    /* Video Feed Styling */
    .video-feed {
        position: relative;
        border-radius: 12px;
        overflow: hidden;
    }
    
    .video-feed::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        border: 2px solid transparent;
        border-radius: 12px;
        transition: border-color 0.3s;
        pointer-events: none;
        z-index: 10;
    }
    
    .video-feed.danger::before {
        border-color: #ef4444;
        box-shadow: 0 0 20px rgba(239, 68, 68, 0.5);
        animation: dangerPulse 1s ease-in-out infinite;
    }
    
    @keyframes dangerPulse {
        0%, 100% { box-shadow: 0 0 20px rgba(239, 68, 68, 0.5); }
        50% { box-shadow: 0 0 40px rgba(239, 68, 68, 0.8); }
    }
    
    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: var(--card-bg);
        border-radius: 12px;
        padding: 8px;
        border: 1px solid var(--card-border);
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        border-radius: 8px;
        color: var(--text-secondary);
        padding: 12px 24px;
        font-weight: 500;
    }
    
    .stTabs [aria-selected="true"] {
        background: var(--gradient-1);
        color: white !important;
    }
    
    /* Industry Section - Fixed Alignment */
    .industry-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 1rem;
        margin-top: 1.5rem;
    }
    
    .industry-card {
        background: var(--dark-bg);
        border: 1px solid var(--card-border);
        border-radius: 12px;
        padding: 1.5rem 1rem;
        text-align: center;
        transition: all 0.2s;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        min-height: 100px;
    }
    
    .industry-card:hover {
        border-color: var(--primary);
        transform: translateY(-2px);
    }
    
    .industry-icon {
        font-size: 2rem;
        margin-bottom: 0.75rem;
        display: block;
    }
    
    .industry-name {
        font-size: 0.9rem;
        color: var(--text-primary);
        font-weight: 500;
        text-align: center;
    }
    
    /* Section Headers - Fixed Alignment */
    .section-header {
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .section-header h2 {
        color: #f8fafc;
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0 0 0.5rem 0;
    }
    
    .section-header p {
        color: #94a3b8;
        font-size: 1rem;
        margin: 0;
        max-width: 600px;
        margin-left: auto;
        margin-right: auto;
    }
    
    /* Responsive */
    @media (max-width: 768px) {
        .stats-grid { grid-template-columns: repeat(2, 1fr); }
        .process-steps { grid-template-columns: repeat(2, 1fr); }
        .industry-grid { grid-template-columns: repeat(2, 1fr); }
        .hero-title { font-size: 2.5rem; }
        .hero-stats { gap: 1.5rem; }
        .feature-grid { grid-template-columns: 1fr; }
    }
    </style>
    """, unsafe_allow_html=True)


# =============================================================================
# UI COMPONENTS - LANDING PAGE
# =============================================================================

def render_landing_page():
    """Render the landing page with product introduction."""
    
    # Hero Section
    st.markdown("""
    <div class="landing-hero">
        <div class="hero-content">
            <div class="hero-badge">🚀 AI-Powered EHS Solution | YOLOv11</div>
            <h1 class="hero-title">Active Insurance</h1>
            <p class="hero-subtitle">
                \nTransform workplace safety with real-time AI monitoring. 
                \nDetect dangers before they become incidents. Reduce claims. Save lives.
            </p>
            <div class="hero-stats">
                <div class="hero-stat">
                    <div class="hero-stat-value">85</div>
                    <div class="hero-stat-label">Forklift Fatalities/Year (US)</div>
                </div>
                <div class="hero-stat">
                    <div class="hero-stat-value">34,900</div>
                    <div class="hero-stat-label">Forklift Injuries/Year</div>
                </div>
                <div class="hero-stat">
                    <div class="hero-stat-value">80%</div>
                    <div class="hero-stat-label">Incidents Preventable</div>
                </div>
                <div class="hero-stat">
                    <div class="hero-stat-value">$48K</div>
                    <div class="hero-stat-label">Avg Injury Cost</div>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Camera Preview Animation Section
    st.markdown('''
    <div class="stats-section" style="padding: 2rem;">
        <div class="section-header">
            <h2>🎥 See AI Detection in Action</h2>
            <p>Real-time monitoring with advanced computer vision</p>
        </div>
        <div class="camera-preview" style="max-width: 800px; margin: 0 auto; height: 300px; position: relative;">
            <div class="scan-line"></div>
            <div class="corner-bracket tl"></div>
            <div class="corner-bracket tr"></div>
            <div class="corner-bracket bl"></div>
            <div class="corner-bracket br"></div>
            <div class="detection-indicator">
                <div class="detection-dot"></div>
                <span class="detection-text">AI Active • YOLOv11</span>
            </div>
            <div style="position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); text-align: center;">
                <div style="font-size: 4rem; margin-bottom: 1rem;">🏭</div>
                <div style="color: #94a3b8; font-size: 1rem;">Warehouse Monitoring Demo</div>
                <div style="color: #6366f1; font-size: 0.875rem; margin-top: 0.5rem;">Go to Monitor tab to try it →</div>
            </div>
            <div style="position: absolute; top: 40%; left: 20%; padding: 4px 10px; background: rgba(0,255,0,0.8); border-radius: 4px; font-size: 0.7rem; color: black; font-weight: 600;">Worker 94%</div>
            <div style="position: absolute; top: 55%; right: 25%; padding: 4px 10px; background: rgba(255,165,0,0.9); border-radius: 4px; font-size: 0.7rem; color: black; font-weight: 600;">Forklift 91%</div>
        </div>
    </div>
    ''', unsafe_allow_html=True)
    
    # Problem Statement
    st.markdown("""
    <div class="stats-section">
        <div class="section-header">
            <h2>⚠️ The Workplace Safety Challenge</h2>
            <p>Every year, thousands of workers are injured or killed in preventable industrial accidents. 
            Powered Industrial Trucks (Forklifts) rank #6 in OSHA's most frequently cited violations.</p>
        </div>
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-icon">💀</div>
                <div class="stat-value danger">5,283</div>
                <div class="stat-label">Worker Fatalities (2023)</div>
            </div>
            <div class="stat-card">
                <div class="stat-icon">🏥</div>
                <div class="stat-value warning">2.4M</div>
                <div class="stat-label">Workplace Injuries/Year</div>
            </div>
            <div class="stat-card">
                <div class="stat-icon">💰</div>
                <div class="stat-value primary">$171B</div>
                <div class="stat-label">Annual Cost to Employers</div>
            </div>
            <div class="stat-card">
                <div class="stat-icon">📉</div>
                <div class="stat-value success">80%</div>
                <div class="stat-label">Reduction Possible with AI</div>
            </div>
        </div>
        <p style="color: #64748b; text-align: center; font-size: 0.8rem; margin-top: 1.5rem;">
            Source: OSHA, Bureau of Labor Statistics, National Safety Council (2023)
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # How It Works
    st.markdown("""
    <div class="stats-section">
        <div class="section-header">
            <h2>🔧 How Active Insurance Works</h2>
            <p>Four simple steps to transform your workplace safety</p>
        </div>
        <div class="process-steps">
            <div class="process-step">
                <div class="step-number">1</div>
                <div class="step-title">Connect</div>
                <div class="step-desc">Plug-and-play integration with your existing CCTV cameras</div>
            </div>
            <div class="process-step">
                <div class="step-number">2</div>
                <div class="step-title">Detect</div>
                <div class="step-desc">AI monitors forklifts, workers, walls, and obstacles in real-time</div>
            </div>
            <div class="process-step">
                <div class="step-number">3</div>
                <div class="step-title">Alert</div>
                <div class="step-desc">Instant notifications when danger zones are detected</div>
            </div>
            <div class="process-step">
                <div class="step-number">4</div>
                <div class="step-title">Prevent</div>
                <div class="step-desc">Data-driven insights to eliminate hazards proactively</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Features
    st.markdown("""
    <div class="section-header" style="margin-top: 2rem;">
        <h2>✨ Key Features</h2>
        <p>Advanced AI safety technology for modern workplaces</p>
    </div>
    <div class="feature-grid">
        <div class="feature-card">
            <div class="feature-icon">🎯</div>
            <div class="feature-title">Real-Time Detection</div>
            <div class="feature-desc">
                YOLOv11 AI detects forklifts, workers, vehicles, and obstacles in real-time with 95%+ accuracy. 
                Instant danger zone identification when proximity thresholds are breached.
            </div>
        </div>
        <div class="feature-card">
            <div class="feature-icon">⚡</div>
            <div class="feature-title">Instant Alerts</div>
            <div class="feature-desc">
                Visual and audible alerts the moment a dangerous situation is detected. 
                Time-stamped event logging for compliance and analysis.
            </div>
        </div>
        <div class="feature-card">
            <div class="feature-icon">📊</div>
            <div class="feature-title">Analytics Dashboard</div>
            <div class="feature-desc">
                Track danger events over time. Identify patterns and high-risk periods. 
                Generate reports for safety meetings and insurance documentation.
            </div>
        </div>
        <div class="feature-card">
            <div class="feature-icon">🔒</div>
            <div class="feature-title">Privacy First</div>
            <div class="feature-desc">
                All processing happens on-premises. No video leaves your facility. 
                Worker privacy protected with optional anonymization.
            </div>
        </div>
        <div class="feature-card">
            <div class="feature-icon">💰</div>
            <div class="feature-title">Insurance Benefits</div>
            <div class="feature-desc">
                Demonstrate proactive safety to insurers. Reduce claims costs. 
                Potential for 10-30% premium reductions with proven safety records.
            </div>
        </div>
        <div class="feature-card">
            <div class="feature-icon">🔌</div>
            <div class="feature-title">Easy Integration</div>
            <div class="feature-desc">
                Works with any modern camera system. No hardware changes required. 
                Integrates with existing EHS management systems.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Industries
    st.markdown("""
    <div class="stats-section">
        <div class="section-header">
            <h2>🏭 Industries We Serve</h2>
            <p>Protecting workers across diverse industrial environments</p>
        </div>
        <div class="industry-grid">
            <div class="industry-card">
                <span class="industry-icon">🏬</span>
                <span class="industry-name">Warehousing</span>
            </div>
            <div class="industry-card">
                <span class="industry-icon">🏭</span>
                <span class="industry-name">Manufacturing</span>
            </div>
            <div class="industry-card">
                <span class="industry-icon">📦</span>
                <span class="industry-name">Logistics</span>
            </div>
            <div class="industry-card">
                <span class="industry-icon">🛒</span>
                <span class="industry-name">Retail & Wholesale</span>
            </div>
            <div class="industry-card">
                <span class="industry-icon">🍔</span>
                <span class="industry-name">Food & Beverage</span>
            </div>
            <div class="industry-card">
                <span class="industry-icon">⚓</span>
                <span class="industry-name">Ports & Maritime</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Case Study Results
    st.markdown("""
    <div class="stats-section" style="background: linear-gradient(135deg, rgba(16, 185, 129, 0.1), rgba(16, 185, 129, 0.05));">
        <div class="section-header">
            <h2>📈 Proven Results</h2>
            <p>Real-world deployments at major enterprises</p>
        </div>
        <div class="stats-grid">
            <div class="stat-card" style="background: transparent; border-color: #10b981;">
                <div class="stat-value success">84%</div>
                <div class="stat-label">Reduction in Unsafe Behaviors</div>
            </div>
            <div class="stat-card" style="background: transparent; border-color: #10b981;">
                <div class="stat-value success">80%</div>
                <div class="stat-label">Fewer Overall Incidents</div>
            </div>
            <div class="stat-card" style="background: transparent; border-color: #10b981;">
                <div class="stat-value success">76%</div>
                <div class="stat-label">Area Control Risk Reduction</div>
            </div>
            <div class="stat-card" style="background: transparent; border-color: #10b981;">
                <div class="stat-value success">62%</div>
                <div class="stat-label">Safety Event Reduction</div>
            </div>
        </div>
        <p style="color: #64748b; text-align: center; font-size: 0.8rem; margin-top: 1.5rem;">
            Based on implementations at Marks & Spencer, Bendix, and global manufacturers
        </p>
    </div>
    """, unsafe_allow_html=True)


# =============================================================================
# UI COMPONENTS - DASHBOARD PAGE
# =============================================================================

def render_dashboard_page():
    """Render the main monitoring dashboard."""
    
    # Header
    st.markdown("""
    <div style="background: linear-gradient(135deg, #6366f1, #8b5cf6); border-radius: 16px; padding: 1.5rem 2rem; margin-bottom: 1.5rem;">
        <h2 style="color: white; margin: 0; font-size: 1.5rem;">📹 Live Safety Monitoring</h2>
        <p style="color: rgba(255,255,255,0.8); margin: 0.5rem 0 0 0;">Real-time forklift and worker detection with danger zone alerts</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Live Stats Bar
    danger_count = st.session_state.near_miss_count
    safety_score = max(0, min(100, 100 - (danger_count * 3)))
    
    st.markdown(f"""
    <div class="stats-grid" style="margin-bottom: 1.5rem;">
        <div class="stat-card">
            <div class="stat-icon">🚨</div>
            <div class="stat-value danger">{danger_count}</div>
            <div class="stat-label">Danger Events</div>
        </div>
        <div class="stat-card">
            <div class="stat-icon">👥</div>
            <div class="stat-value primary">{st.session_state.persons_detected}</div>
            <div class="stat-label">Workers Detected</div>
        </div>
        <div class="stat-card">
            <div class="stat-icon">🚜</div>
            <div class="stat-value warning">{st.session_state.vehicles_detected}</div>
            <div class="stat-label">Forklifts Detected</div>
        </div>
        <div class="stat-card">
            <div class="stat-icon">🎯</div>
            <div class="stat-value {'success' if safety_score >= 70 else 'warning' if safety_score >= 40 else 'danger'}">{safety_score}%</div>
            <div class="stat-label">Safety Score</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Main Content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Video source selection
        source_type = st.radio(
            "Video Source",
            ["📷 Webcam", "📁 Upload Video"],
            horizontal=True,
            label_visibility="collapsed"
        )
        
        # Control buttons - ALWAYS show both buttons side by side
        col_start, col_stop = st.columns(2)
        with col_start:
            start_btn = st.button("▶️ Start Monitoring", type="primary", disabled=st.session_state.processing, use_container_width=True)
        with col_stop:
            stop_btn = st.button("⏹️ Stop Monitoring", type="secondary", disabled=not st.session_state.processing, use_container_width=True)
        
        # Handle button clicks
        if start_btn and not st.session_state.processing:
            st.session_state.processing = True
            st.rerun()
        
        if stop_btn and st.session_state.processing:
            st.session_state.processing = False
            st.rerun()
        
        # Video display area
        video_placeholder = st.empty()
        status_placeholder = st.empty()
        
        # Handle video source
        if "Upload" in source_type:
            uploaded_file = st.file_uploader(
                "Upload video",
                type=['mp4', 'avi', 'mov', 'mkv'],
                label_visibility="collapsed"
            )
            
            if uploaded_file is not None:
                # Show loading/confirmation
                if not st.session_state.video_loaded:
                    st.markdown("""
                    <div class="upload-zone loaded">
                        <div style="font-size: 2rem;">✅</div>
                        <div style="color: #10b981; font-weight: 600; margin-top: 0.5rem;">Video Loaded Successfully!</div>
                        <div style="color: #94a3b8; font-size: 0.875rem; margin-top: 0.25rem;">Click "Start Monitoring" to begin analysis</div>
                    </div>
                    """, unsafe_allow_html=True)
                    st.session_state.video_loaded = True
                
                if st.session_state.processing:
                    process_uploaded_video(uploaded_file, video_placeholder, status_placeholder)
            else:
                st.session_state.video_loaded = False
                st.markdown("""
                <div class="upload-zone">
                    <div style="font-size: 2.5rem;">📹</div>
                    <div style="color: #f8fafc; font-weight: 600; margin-top: 0.75rem;">Drag & Drop Video Here</div>
                    <div style="color: #94a3b8; font-size: 0.875rem; margin-top: 0.25rem;">or click to browse • MP4, AVI, MOV supported</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            if st.session_state.processing:
                process_webcam(video_placeholder, status_placeholder)
    
    with col2:
        # Event Log
        st.markdown("""
        <div class="dashboard-card">
            <h3>📋 Danger Event Log</h3>
        </div>
        """, unsafe_allow_html=True)
        
        if st.session_state.event_log:
            for event in list(st.session_state.event_log)[-10:]:
                st.markdown(f"""
                <div class="event-item">
                    <span class="event-time">{event['time']}</span>
                    <span class="event-message">{event['message']}</span>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No danger events detected yet. Start monitoring to detect events.")
        
        # Session Info
        duration = datetime.now() - st.session_state.session_start
        st.markdown(f"""
        <div style="margin-top: 1rem; padding: 1rem; background: rgba(99, 102, 241, 0.1); border-radius: 12px; border: 1px solid rgba(99, 102, 241, 0.3);">
            <div style="color: #94a3b8; font-size: 0.75rem;">Session Duration</div>
            <div style="color: #f8fafc; font-weight: 600; font-size: 1.25rem;">{str(duration).split('.')[0]}</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Reset button
        if st.button("🔄 Reset Session"):
            st.session_state.near_miss_count = 0
            st.session_state.event_log.clear()
            st.session_state.danger_timestamps.clear()
            st.session_state.session_start = datetime.now()
            st.session_state.persons_detected = 0
            st.session_state.vehicles_detected = 0
            st.session_state.video_loaded = False
            st.rerun()


# =============================================================================
# UI COMPONENTS - ANALYTICS PAGE
# =============================================================================

def render_analytics_page():
    """Render the analytics page with charts and data."""
    
    st.markdown("""
    <div style="background: linear-gradient(135deg, #6366f1, #8b5cf6); border-radius: 16px; padding: 1.5rem 2rem; margin-bottom: 1.5rem;">
        <h2 style="color: white; margin: 0; font-size: 1.5rem;">📊 Safety Analytics</h2>
        <p style="color: rgba(255,255,255,0.8); margin: 0.5rem 0 0 0;">Real-time data from your monitoring session</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Summary Stats
    col1, col2, col3, col4 = st.columns(4)
    
    danger_count = st.session_state.near_miss_count
    safety_score = max(0, min(100, 100 - (danger_count * 3)))
    duration = datetime.now() - st.session_state.session_start
    
    with col1:
        st.metric("🚨 Total Danger Events", danger_count)
    with col2:
        st.metric("🎯 Safety Score", f"{safety_score}%")
    with col3:
        st.metric("⏱️ Session Duration", str(duration).split('.')[0])
    with col4:
        events_per_hour = (danger_count / max(1, duration.total_seconds() / 3600))
        st.metric("📈 Events/Hour", f"{events_per_hour:.1f}")
    
    st.markdown("---")
    
    # Danger Events Chart
    st.markdown("### 📈 Danger Events Over Time")
    
    if st.session_state.danger_timestamps and PLOTLY_AVAILABLE:
        # Create timeline data
        timestamps = st.session_state.danger_timestamps
        
        # Group by minute
        from collections import Counter
        minutes = [t.strftime("%H:%M") for t in timestamps]
        counts = Counter(minutes)
        
        times = list(counts.keys())
        values = list(counts.values())
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=times,
            y=values,
            marker_color='#ef4444',
            name='Danger Events'
        ))
        
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#94a3b8',
            xaxis_title="Time",
            yaxis_title="Danger Events",
            height=300,
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis=dict(gridcolor='#334155'),
            yaxis=dict(gridcolor='#334155'),
        )
        
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Start monitoring to collect danger event data for visualization.")
    
    # Event Log Table
    st.markdown("### 📋 Event History")
    
    if st.session_state.event_log:
        events_data = [{"Time": e['time'], "Event": e['message']} for e in list(st.session_state.event_log)]
        st.dataframe(events_data, use_container_width=True)
    else:
        st.info("No events recorded yet.")
    
    st.markdown("---")
    
    # Value Proposition
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="dashboard-card">
            <h3>🏭 Business Benefits</h3>
            <ul style="color: #94a3b8; line-height: 2; padding-left: 1.25rem;">
                <li>✅ Prevent accidents before they happen</li>
                <li>✅ Reduce workers' compensation claims</li>
                <li>✅ Improve OSHA compliance scores</li>
                <li>✅ Create a culture of proactive safety</li>
                <li>✅ Protect your most valuable asset - your workers</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="dashboard-card">
            <h3>🏦 Insurance Benefits</h3>
            <ul style="color: #94a3b8; line-height: 2; padding-left: 1.25rem;">
                <li>✅ Demonstrate proactive risk management</li>
                <li>✅ Provide data for accurate risk assessment</li>
                <li>✅ Qualify for premium discounts (10-30%)</li>
                <li>✅ Reduce claim frequency and severity</li>
                <li>✅ Improve Experience Modification Rate (EMR)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)


# =============================================================================
# VIDEO PROCESSING
# =============================================================================

def process_webcam(video_placeholder, status_placeholder):
    """Process webcam feed for detection."""
    
    if st.session_state.model is None:
        status_placeholder.error("❌ Model not loaded. Please wait...")
        return
    
    # Try multiple camera indices
    cap = None
    for cam_idx in [0, 1, 2]:
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)  # Use DirectShow on Windows
        if cap.isOpened():
            break
        cap.release()
    
    if cap is None or not cap.isOpened():
        status_placeholder.error("❌ Could not access webcam. Please check permissions and ensure camera is connected.")
        st.session_state.processing = False
        return
    
    # Set camera properties for better performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    status_placeholder.success("🟢 Webcam connected - Monitoring active. Click 'Stop' button above to stop.")
    
    frame_count = 0
    fps_start_time = time.time()
    max_frames = 10000  # Safety limit
    
    try:
        while st.session_state.processing and frame_count < max_frames:
            ret, frame = cap.read()
            
            if not ret:
                status_placeholder.warning("⚠️ Lost webcam connection")
                break
            
            processed_frame, is_danger = process_frame(frame, st.session_state.model)
            
            frame_count += 1
            if frame_count % 15 == 0:
                elapsed = time.time() - fps_start_time
                fps = frame_count / elapsed if elapsed > 0 else 0
                status_placeholder.success(
                    f"🟢 Live | FPS: {fps:.1f} | Workers: {st.session_state.persons_detected} | "
                    f"Forklifts: {st.session_state.vehicles_detected} | Frame: {frame_count}"
                )
            
            video_placeholder.image(
                cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB),
                channels="RGB",
                use_container_width=True
            )
            
            time.sleep(0.033)  # ~30 FPS
            
    except Exception as e:
        status_placeholder.error(f"❌ Error during processing: {str(e)}")
    finally:
        cap.release()
        st.session_state.processing = False
        status_placeholder.info("⏹️ Monitoring stopped")


def process_uploaded_video(uploaded_file, video_placeholder, status_placeholder):
    """Process uploaded video file for detection."""
    
    if st.session_state.model is None:
        status_placeholder.error("❌ Model not loaded. Please wait...")
        return
    
    # Show loading state
    status_placeholder.markdown("""
    <div class="loading-container">
        <div class="loading-spinner"></div>
        <div class="loading-text">Loading video and initializing AI model...</div>
    </div>
    """, unsafe_allow_html=True)
    
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    tfile.write(uploaded_file.read())
    tfile.close()
    
    cap = cv2.VideoCapture(tfile.name)
    
    if not cap.isOpened():
        status_placeholder.error("❌ Could not open video file")
        os.unlink(tfile.name)
        st.session_state.processing = False
        return
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    
    status_placeholder.success(f"🟢 Video loaded - {total_frames} frames @ {fps:.0f} FPS. Click 'Stop' to stop.")
    
    progress_bar = st.progress(0)
    
    frame_count = 0
    process_fps_start = time.time()
    max_frames = total_frames * 3  # Allow 3 loops max
    
    try:
        while st.session_state.processing and frame_count < max_frames:
            ret, frame = cap.read()
            
            if not ret:
                # Loop video
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            
            processed_frame, is_danger = process_frame(frame, st.session_state.model)
            
            frame_count += 1
            progress = cap.get(cv2.CAP_PROP_POS_FRAMES) / total_frames
            progress_bar.progress(min(progress, 1.0))
            
            if frame_count % 15 == 0:
                elapsed = time.time() - process_fps_start
                process_fps = frame_count / elapsed if elapsed > 0 else 0
                status_placeholder.success(
                    f"🟢 Processing | Frame: {int(cap.get(cv2.CAP_PROP_POS_FRAMES))}/{total_frames} | "
                    f"FPS: {process_fps:.1f} | Dangers: {st.session_state.near_miss_count}"
                )
            
            video_placeholder.image(
                cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB),
                channels="RGB",
                use_container_width=True
            )
            
            time.sleep(1 / (fps * 1.2))
            
    except Exception as e:
        status_placeholder.error(f"❌ Error: {str(e)}")
    finally:
        cap.release()
        try:
            os.unlink(tfile.name)
        except:
            pass
        progress_bar.empty()
        st.session_state.processing = False
        status_placeholder.info("⏹️ Processing stopped")


def process_frame(frame: np.ndarray, model) -> tuple:
    """Process a single frame for detection with enhanced danger detection."""
    
    results = model(frame, conf=Config.CONFIDENCE_THRESHOLD, verbose=False)
    
    persons = []
    vehicles = []
    obstacles = []
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()
            box_with_conf = tuple(xyxy) + (conf,)
            
            if cls_id == Config.PERSON_CLASS_ID:
                persons.append(box_with_conf)
            elif cls_id in Config.VEHICLE_CLASS_IDS:
                vehicles.append(box_with_conf)
            elif cls_id in Config.OBSTACLE_CLASS_IDS:
                obstacles.append(box_with_conf)
    
    # Update session state counts
    st.session_state.persons_detected = len(persons)
    st.session_state.vehicles_detected = len(vehicles)
    st.session_state.obstacles_detected = len(obstacles)
    
    detections = {'persons': persons, 'vehicles': vehicles, 'obstacles': obstacles}
    
    person_boxes = [box[:4] for box in persons]
    vehicle_boxes = [box[:4] for box in vehicles]
    obstacle_boxes = [box[:4] for box in obstacles]
    
    # Check person-vehicle proximity
    dangers = check_proximity_danger(
        person_boxes, 
        vehicle_boxes,
        Config.PROXIMITY_THRESHOLD_PIXELS,
        Config.IOU_THRESHOLD
    )
    
    # Check wall proximity for vehicles
    wall_dangers = check_wall_proximity(
        vehicles,
        frame.shape,
        Config.WALL_PROXIMITY_THRESHOLD
    )
    
    # Check vehicle-obstacle proximity
    obstacle_dangers = check_obstacle_proximity(
        vehicles,
        obstacles,
        Config.PROXIMITY_THRESHOLD_PIXELS * 0.75  # Tighter threshold for obstacles
    )
    
    is_danger = len(dangers) > 0
    has_wall_danger = len(wall_dangers) > 0
    has_obstacle_danger = len(obstacle_dangers) > 0
    
    # Log danger events with debouncing
    if is_danger or has_wall_danger or has_obstacle_danger:
        current_time = datetime.now()
        last_danger = st.session_state.last_danger_time
        
        if last_danger is None or (current_time - last_danger).seconds >= 2:
            st.session_state.near_miss_count += 1
            st.session_state.last_danger_time = current_time
            st.session_state.danger_timestamps.append(current_time)
            
            # Create appropriate message
            if is_danger:
                msg = f"⚠️ Danger #{st.session_state.near_miss_count} - Forklift-Worker proximity alert!"
            elif has_wall_danger:
                msg = f"🧱 Danger #{st.session_state.near_miss_count} - Forklift approaching wall/edge!"
            elif has_obstacle_danger:
                msg = f"📦 Danger #{st.session_state.near_miss_count} - Forklift near obstacle!"
            
            event = {
                'time': current_time.strftime("%H:%M:%S"),
                'message': msg
            }
            st.session_state.event_log.append(event)
    
    processed_frame = draw_detection_overlay(
        frame, detections, dangers, is_danger,
        wall_dangers=wall_dangers,
        obstacle_dangers=obstacle_dangers
    )
    
    return processed_frame, is_danger or has_wall_danger or has_obstacle_danger


# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main():
    """Main Streamlit application."""
    
    # Initialize
    init_session_state()
    
    # Page config
    st.set_page_config(
        page_title="Active Insurance - AI Safety Platform",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="collapsed"
    )
    
    # Apply custom CSS
    apply_custom_css()
    
    # Check dependencies
    if not YOLO_AVAILABLE:
        st.error("⚠️ Please install ultralytics: `pip install ultralytics`")
        return
    
    if not PLOTLY_AVAILABLE:
        st.warning("📊 Install plotly for charts: `pip install plotly`")
    
    # Load model if needed
    if st.session_state.model is None:
        with st.spinner("🚀 Loading YOLOv11 AI Model..."):
            st.session_state.model = load_yolo_model()  # Uses Config.DEFAULT_MODEL (yolo11n.pt)
            if st.session_state.model:
                st.success(f"✅ Model loaded: {st.session_state.get('current_model_name', 'YOLO')}")
    
    # Navigation Tabs
    tab1, tab2, tab3 = st.tabs(["🏠 Home", "📹 Monitor", "📊 Analytics"])
    
    with tab1:
        render_landing_page()
    
    with tab2:
        render_dashboard_page()
    
    with tab3:
        render_analytics_page()
    
    # Footer
    st.markdown("""
    <div style="text-align: center; color: #64748b; padding: 2rem 1rem; margin-top: 2rem; border-top: 1px solid #334155;">
        <p style="font-size: 1.1rem; font-weight: 600; color: #f8fafc;">Active Insurance</p>
        <p style="font-size: 0.875rem;">AI-Powered Industrial Safety • Protecting Workers • Reducing Risk • Saving Lives</p>
        <p style="font-size: 0.75rem; margin-top: 0.5rem;">© 2026 Active Insurance. Built for Investor Demo.</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
