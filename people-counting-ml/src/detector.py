"""
Person Detection Module
Supports MobileNet SSD and YOLO models for person detection
"""

import cv2
import numpy as np
from config import *


class PersonDetector:
    """
    Person detector using deep learning models
    """
    
    def __init__(self, model_type="mobilenet_ssd"):
        """
        Initialize the person detector
        
        Args:
            model_type (str): Type of model to use ("mobilenet_ssd" or "yolo")
        """
        self.model_type = model_type
        self.net = None
        self.classes = None
        
        if model_type == "mobilenet_ssd":
            self._load_mobilenet_ssd()
        elif model_type == "yolo":
            self._load_yolo()
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def _load_mobilenet_ssd(self):
        """Load MobileNet SSD model"""
        try:
            print("[INFO] Loading MobileNet SSD model...")
            self.net = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, MODEL_PATH)
            self.classes = CLASSES
            print("[INFO] MobileNet SSD model loaded successfully")
        except Exception as e:
            print(f"[ERROR] Failed to load MobileNet SSD model: {e}")
            print("[INFO] Please download the model files:")
            print("  - MobileNetSSD_deploy.prototxt")
            print("  - MobileNetSSD_deploy.caffemodel")
            raise
    
    def _load_yolo(self):
        """Load YOLO model"""
        try:
            print("[INFO] Loading YOLO model...")
            self.net = cv2.dnn.readNetFromDarknet(YOLO_CONFIG_PATH, YOLO_WEIGHTS_PATH)
            
            # Load class names
            with open(YOLO_CLASSES_PATH, 'r') as f:
                self.classes = [line.strip() for line in f.readlines()]
            
            print("[INFO] YOLO model loaded successfully")
        except Exception as e:
            print(f"[ERROR] Failed to load YOLO model: {e}")
            print("[INFO] Please download the YOLO files:")
            print("  - yolov3.cfg")
            print("  - yolov3.weights")
            print("  - coco.names")
            raise
    
    def detect(self, frame):
        """
        Detect persons in the frame
        
        Args:
            frame: Input frame (BGR image)
            
        Returns:
            list: List of bounding boxes [(x, y, w, h), ...]
        """
        if self.model_type == "mobilenet_ssd":
            return self._detect_mobilenet_ssd(frame)
        elif self.model_type == "yolo":
            return self._detect_yolo(frame)
    
    def _detect_mobilenet_ssd(self, frame):
        """
        Detect persons using MobileNet SSD
        
        Args:
            frame: Input frame
            
        Returns:
            list: List of bounding boxes
        """
        (h, w) = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            0.007843,
            (300, 300),
            127.5
        )
        
        self.net.setInput(blob)
        detections = self.net.forward()
        
        boxes = []
        
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            if confidence > CONFIDENCE_THRESHOLD:
                idx = int(detections[0, 0, i, 1])
                
                # Check if detected object is a person
                if idx == PERSON_CLASS_ID:
                    box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                    (startX, startY, endX, endY) = box.astype("int")
                    
                    # Convert to (x, y, w, h) format
                    boxes.append((startX, startY, endX - startX, endY - startY))
        
        return boxes
    
    def _detect_yolo(self, frame):
        """
        Detect persons using YOLO
        
        Args:
            frame: Input frame
            
        Returns:
            list: List of bounding boxes
        """
        (h, w) = frame.shape[:2]
        
        # Create blob from image
        blob = cv2.dnn.blobFromImage(
            frame,
            1/255.0,
            (416, 416),
            swapRB=True,
            crop=False
        )
        
        self.net.setInput(blob)
        
        # Get output layer names
        ln = self.net.getLayerNames()
        ln = [ln[i - 1] for i in self.net.getUnconnectedOutLayers()]
        
        # Forward pass
        layer_outputs = self.net.forward(ln)
        
        boxes = []
        confidences = []
        
        for output in layer_outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                # Check if detected object is a person (class_id 0 in COCO)
                if class_id == 0 and confidence > CONFIDENCE_THRESHOLD:
                    box = detection[0:4] * np.array([w, h, w, h])
                    (centerX, centerY, width, height) = box.astype("int")
                    
                    x = int(centerX - (width / 2))
                    y = int(centerY - (height / 2))
                    
                    boxes.append([x, y, int(width), int(height)])
                    confidences.append(float(confidence))
        
        # Apply non-maxima suppression
        if len(boxes) > 0:
            indices = cv2.dnn.NMSBoxes(
                boxes,
                confidences,
                CONFIDENCE_THRESHOLD,
                NMS_THRESHOLD
            )
            
            if len(indices) > 0:
                return [boxes[i] for i in indices.flatten()]
        
        return []
