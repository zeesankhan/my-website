"""
Configuration file for People Counting System
"""

# Model Configuration
MODEL_TYPE = "mobilenet_ssd"  # Options: "mobilenet_ssd", "yolo"
CONFIDENCE_THRESHOLD = 0.4
NMS_THRESHOLD = 0.3

# MobileNet SSD Configuration
PROTOTXT_PATH = "models/MobileNetSSD_deploy.prototxt"
MODEL_PATH = "models/MobileNetSSD_deploy.caffemodel"

# YOLO Configuration (alternative)
YOLO_CONFIG_PATH = "models/yolov3.cfg"
YOLO_WEIGHTS_PATH = "models/yolov3.weights"
YOLO_CLASSES_PATH = "models/coco.names"

# Tracking Configuration
MAX_DISAPPEARED = 50  # Maximum frames object can disappear before deregistration
MAX_DISTANCE = 50     # Maximum distance for centroid matching

# Counting Line Configuration
# Line position as percentage of frame height (0.0 to 1.0)
LINE_POSITION = 0.5   # Middle of the frame
LINE_THICKNESS = 2
LINE_COLOR = (0, 255, 255)  # Yellow in BGR

# Visualization Configuration
SHOW_TRACKING_INFO = True
SHOW_BOUNDING_BOXES = True
FONT_SCALE = 0.5
FONT_THICKNESS = 2
BOX_COLOR = (0, 255, 0)  # Green in BGR
TEXT_COLOR = (255, 255, 255)  # White in BGR

# Video Configuration
OUTPUT_VIDEO_CODEC = "XVID"
OUTPUT_FPS = 30

# Classes to detect (for MobileNet SSD)
CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
           "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
           "dog", "horse", "motorbike", "person", "pottedplant", "sheep",
           "sofa", "train", "tvmonitor"]

# Person class index
PERSON_CLASS_ID = 15
