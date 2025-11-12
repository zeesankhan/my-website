"""
People Counter Module
Handles entry/exit counting logic with line crossing detection
"""

import numpy as np
from collections import OrderedDict
from config import LINE_POSITION


class PeopleCounter:
    """
    Counts people entering and exiting based on line crossing
    """
    
    def __init__(self, line_position=LINE_POSITION):
        """
        Initialize the people counter
        
        Args:
            line_position (float): Position of counting line (0.0 to 1.0)
        """
        self.line_position = line_position
        self.tracked_objects = OrderedDict()
        self.entry_count = 0
        self.exit_count = 0
        self.counted_ids = set()
        
    def set_line_position(self, frame_height):
        """
        Calculate actual line position in pixels
        
        Args:
            frame_height (int): Height of the frame
            
        Returns:
            int: Y-coordinate of the counting line
        """
        return int(frame_height * self.line_position)
    
    def update(self, objects, line_y):
        """
        Update counter with tracked objects
        
        Args:
            objects (OrderedDict): Tracked objects {id: (centroid, bbox)}
            line_y (int): Y-coordinate of the counting line
            
        Returns:
            tuple: (entry_count, exit_count, crossing_info)
        """
        crossing_info = []
        
        for object_id, (centroid, bbox) in objects.items():
            cX, cY = centroid
            
            # Check if this is a new object
            if object_id not in self.tracked_objects:
                self.tracked_objects[object_id] = {
                    'centroids': [centroid],
                    'counted': False,
                    'direction': None
                }
            else:
                # Add current centroid to history
                self.tracked_objects[object_id]['centroids'].append(centroid)
                
                # Keep only last 10 positions for efficiency
                if len(self.tracked_objects[object_id]['centroids']) > 10:
                    self.tracked_objects[object_id]['centroids'].pop(0)
            
            # Check for line crossing only if not already counted
            if not self.tracked_objects[object_id]['counted']:
                centroids = self.tracked_objects[object_id]['centroids']
                
                # Need at least 2 points to determine direction
                if len(centroids) >= 2:
                    # Get previous and current Y positions
                    prev_y = centroids[-2][1]
                    curr_y = centroids[-1][1]
                    
                    # Check if line was crossed
                    if self._check_line_crossing(prev_y, curr_y, line_y):
                        direction = self._determine_direction(prev_y, curr_y, line_y)
                        
                        if direction == "down":
                            self.entry_count += 1
                            self.tracked_objects[object_id]['counted'] = True
                            self.tracked_objects[object_id]['direction'] = "entry"
                            crossing_info.append((object_id, "entry", centroid))
                        
                        elif direction == "up":
                            self.exit_count += 1
                            self.tracked_objects[object_id]['counted'] = True
                            self.tracked_objects[object_id]['direction'] = "exit"
                            crossing_info.append((object_id, "exit", centroid))
        
        # Clean up old tracked objects that are no longer being tracked
        current_ids = set(objects.keys())
        tracked_ids = set(self.tracked_objects.keys())
        old_ids = tracked_ids - current_ids
        
        for old_id in old_ids:
            del self.tracked_objects[old_id]
        
        return self.entry_count, self.exit_count, crossing_info
    
    def _check_line_crossing(self, prev_y, curr_y, line_y):
        """
        Check if the line was crossed between two positions
        
        Args:
            prev_y (int): Previous Y position
            curr_y (int): Current Y position
            line_y (int): Y position of the counting line
            
        Returns:
            bool: True if line was crossed
        """
        # Check if the line is between previous and current positions
        return (prev_y < line_y <= curr_y) or (prev_y > line_y >= curr_y)
    
    def _determine_direction(self, prev_y, curr_y, line_y):
        """
        Determine direction of movement (up or down)
        
        Args:
            prev_y (int): Previous Y position
            curr_y (int): Current Y position
            line_y (int): Y position of the counting line
            
        Returns:
            str: "up" or "down"
        """
        if prev_y < line_y and curr_y >= line_y:
            return "down"  # Moving downward (entry)
        elif prev_y > line_y and curr_y <= line_y:
            return "up"    # Moving upward (exit)
        return None
    
    def get_counts(self):
        """
        Get current entry and exit counts
        
        Returns:
            tuple: (entry_count, exit_count)
        """
        return self.entry_count, self.exit_count
    
    def reset_counts(self):
        """Reset all counters"""
        self.entry_count = 0
        self.exit_count = 0
        self.tracked_objects.clear()
        self.counted_ids.clear()
    
    def get_statistics(self):
        """
        Get detailed statistics
        
        Returns:
            dict: Statistics dictionary
        """
        total = self.entry_count + self.exit_count
        current_inside = self.entry_count - self.exit_count
        
        return {
            'entry_count': self.entry_count,
            'exit_count': self.exit_count,
            'total_crossings': total,
            'current_inside': current_inside,
            'tracked_objects': len(self.tracked_objects)
        }
