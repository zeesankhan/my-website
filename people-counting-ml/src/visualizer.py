"""
Visualization Module
Handles drawing and display of tracking information
"""

import cv2
from config import *


class Visualizer:
    """
    Handles visualization of detection, tracking, and counting
    """
    
    def __init__(self):
        """Initialize the visualizer"""
        self.colors = {}
    
    def _get_color(self, object_id):
        """
        Get a consistent color for an object ID
        
        Args:
            object_id: ID of the object
            
        Returns:
            tuple: BGR color
        """
        if object_id not in self.colors:
            # Generate a random color for this ID
            import random
            random.seed(object_id)
            self.colors[object_id] = (
                random.randint(0, 255),
                random.randint(0, 255),
                random.randint(0, 255)
            )
        return self.colors[object_id]
    
    def draw_counting_line(self, frame, line_y):
        """
        Draw the counting line on the frame
        
        Args:
            frame: Input frame
            line_y (int): Y-coordinate of the line
            
        Returns:
            frame: Frame with line drawn
        """
        h, w = frame.shape[:2]
        cv2.line(frame, (0, line_y), (w, line_y), LINE_COLOR, LINE_THICKNESS)
        
        # Add text label
        cv2.putText(
            frame,
            "Counting Line",
            (10, line_y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            FONT_SCALE,
            LINE_COLOR,
            FONT_THICKNESS
        )
        
        return frame
    
    def draw_detections(self, frame, objects):
        """
        Draw bounding boxes and IDs for tracked objects
        
        Args:
            frame: Input frame
            objects (OrderedDict): Tracked objects {id: (centroid, bbox)}
            
        Returns:
            frame: Frame with detections drawn
        """
        for object_id, (centroid, bbox) in objects.items():
            x, y, w, h = bbox
            cX, cY = centroid
            
            # Get color for this object
            color = self._get_color(object_id)
            
            # Draw bounding box
            if SHOW_BOUNDING_BOXES:
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            # Draw centroid
            cv2.circle(frame, (cX, cY), 4, color, -1)
            
            # Draw ID
            if SHOW_TRACKING_INFO:
                text = f"ID: {object_id}"
                cv2.putText(
                    frame,
                    text,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    FONT_SCALE,
                    color,
                    FONT_THICKNESS
                )
        
        return frame
    
    def draw_statistics(self, frame, entry_count, exit_count, fps=0):
        """
        Draw statistics on the frame
        
        Args:
            frame: Input frame
            entry_count (int): Number of entries
            exit_count (int): Number of exits
            fps (float): Current FPS
            
        Returns:
            frame: Frame with statistics drawn
        """
        h, w = frame.shape[:2]
        
        # Create semi-transparent overlay for statistics
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (300, 150), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Draw statistics text
        y_offset = 40
        line_height = 30
        
        stats = [
            f"Entries: {entry_count}",
            f"Exits: {exit_count}",
            f"Current Inside: {entry_count - exit_count}",
            f"FPS: {fps:.1f}"
        ]
        
        for i, stat in enumerate(stats):
            cv2.putText(
                frame,
                stat,
                (20, y_offset + i * line_height),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
        
        return frame
    
    def draw_crossing_event(self, frame, centroid, event_type):
        """
        Draw a visual indicator for crossing events
        
        Args:
            frame: Input frame
            centroid: (x, y) position of the crossing
            event_type (str): "entry" or "exit"
            
        Returns:
            frame: Frame with event indicator
        """
        cX, cY = centroid
        
        if event_type == "entry":
            color = (0, 255, 0)  # Green for entry
            text = "ENTRY"
        else:
            color = (0, 0, 255)  # Red for exit
            text = "EXIT"
        
        # Draw circle at crossing point
        cv2.circle(frame, (cX, cY), 20, color, 3)
        
        # Draw text
        cv2.putText(
            frame,
            text,
            (cX - 30, cY - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )
        
        return frame
