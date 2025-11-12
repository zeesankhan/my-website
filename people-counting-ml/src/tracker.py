"""
Centroid Tracking Algorithm
Tracks objects across frames using centroid distance
"""

import numpy as np
from scipy.spatial import distance as dist
from collections import OrderedDict
from config import MAX_DISAPPEARED, MAX_DISTANCE


class CentroidTracker:
    """
    Centroid-based object tracker
    """
    
    def __init__(self, max_disappeared=MAX_DISAPPEARED, max_distance=MAX_DISTANCE):
        """
        Initialize the centroid tracker
        
        Args:
            max_disappeared (int): Maximum frames an object can be missing
            max_distance (int): Maximum distance for matching centroids
        """
        self.next_object_id = 0
        self.objects = OrderedDict()
        self.disappeared = OrderedDict()
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        
        # Store bounding boxes for each tracked object
        self.bboxes = OrderedDict()
    
    def register(self, centroid, bbox):
        """
        Register a new object with a unique ID
        
        Args:
            centroid: (x, y) coordinates of the centroid
            bbox: Bounding box (x, y, w, h)
        """
        self.objects[self.next_object_id] = centroid
        self.bboxes[self.next_object_id] = bbox
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1
    
    def deregister(self, object_id):
        """
        Remove an object from tracking
        
        Args:
            object_id: ID of the object to remove
        """
        del self.objects[object_id]
        del self.bboxes[object_id]
        del self.disappeared[object_id]
    
    def update(self, rects):
        """
        Update tracked objects with new detections
        
        Args:
            rects: List of bounding boxes [(x, y, w, h), ...]
            
        Returns:
            OrderedDict: Dictionary of tracked objects {id: (centroid, bbox)}
        """
        # If no detections, mark all objects as disappeared
        if len(rects) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            
            return self.get_objects()
        
        # Calculate centroids for input rectangles
        input_centroids = np.zeros((len(rects), 2), dtype="int")
        
        for (i, (x, y, w, h)) in enumerate(rects):
            cX = int(x + w / 2.0)
            cY = int(y + h / 2.0)
            input_centroids[i] = (cX, cY)
        
        # If no objects are being tracked, register all
        if len(self.objects) == 0:
            for i in range(len(input_centroids)):
                self.register(input_centroids[i], rects[i])
        
        else:
            # Get current object IDs and centroids
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())
            
            # Calculate distance between each pair of object centroids and input centroids
            D = dist.cdist(np.array(object_centroids), input_centroids)
            
            # Find the smallest value in each row and sort based on minimum values
            rows = D.min(axis=1).argsort()
            
            # Find the smallest value in each column and sort
            cols = D.argmin(axis=1)[rows]
            
            # Track which rows and columns we have examined
            used_rows = set()
            used_cols = set()
            
            # Loop over the combination of (row, column) index tuples
            for (row, col) in zip(rows, cols):
                # Ignore if already examined
                if row in used_rows or col in used_cols:
                    continue
                
                # Check if distance is within threshold
                if D[row, col] > self.max_distance:
                    continue
                
                # Update the centroid and reset disappeared counter
                object_id = object_ids[row]
                self.objects[object_id] = input_centroids[col]
                self.bboxes[object_id] = rects[col]
                self.disappeared[object_id] = 0
                
                # Mark as examined
                used_rows.add(row)
                used_cols.add(col)
            
            # Compute row and column indices not yet examined
            unused_rows = set(range(D.shape[0])) - used_rows
            unused_cols = set(range(D.shape[1])) - used_cols
            
            # If number of object centroids >= number of input centroids,
            # check if some objects have disappeared
            if D.shape[0] >= D.shape[1]:
                for row in unused_rows:
                    object_id = object_ids[row]
                    self.disappeared[object_id] += 1
                    
                    if self.disappeared[object_id] > self.max_disappeared:
                        self.deregister(object_id)
            
            # Otherwise, register new objects
            else:
                for col in unused_cols:
                    self.register(input_centroids[col], rects[col])
        
        return self.get_objects()
    
    def get_objects(self):
        """
        Get all tracked objects with their centroids and bounding boxes
        
        Returns:
            OrderedDict: {object_id: (centroid, bbox)}
        """
        result = OrderedDict()
        for object_id in self.objects.keys():
            result[object_id] = (self.objects[object_id], self.bboxes[object_id])
        return result
