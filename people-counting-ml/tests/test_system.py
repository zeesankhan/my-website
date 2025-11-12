"""
Unit tests for People Counting System
"""

import unittest
import sys
import os
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from tracker import CentroidTracker
from counter import PeopleCounter


class TestCentroidTracker(unittest.TestCase):
    """Test cases for CentroidTracker"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.tracker = CentroidTracker(max_disappeared=5, max_distance=50)
    
    def test_initialization(self):
        """Test tracker initialization"""
        self.assertEqual(self.tracker.next_object_id, 0)
        self.assertEqual(len(self.tracker.objects), 0)
    
    def test_register_object(self):
        """Test object registration"""
        centroid = (100, 100)
        bbox = (90, 90, 20, 20)
        
        self.tracker.register(centroid, bbox)
        
        self.assertEqual(self.tracker.next_object_id, 1)
        self.assertEqual(len(self.tracker.objects), 1)
        self.assertIn(0, self.tracker.objects)
    
    def test_update_with_empty_detections(self):
        """Test update with no detections"""
        # Register an object
        self.tracker.register((100, 100), (90, 90, 20, 20))
        
        # Update with empty detections
        objects = self.tracker.update([])
        
        # Object should still exist but disappeared counter incremented
        self.assertEqual(len(objects), 1)
        self.assertEqual(self.tracker.disappeared[0], 1)
    
    def test_update_with_new_detections(self):
        """Test update with new detections"""
        rects = [(90, 90, 20, 20), (200, 200, 20, 20)]
        
        objects = self.tracker.update(rects)
        
        self.assertEqual(len(objects), 2)
        self.assertEqual(self.tracker.next_object_id, 2)
    
    def test_deregister_disappeared_objects(self):
        """Test deregistration of disappeared objects"""
        self.tracker.register((100, 100), (90, 90, 20, 20))
        
        # Update with empty detections multiple times
        for _ in range(6):
            self.tracker.update([])
        
        # Object should be deregistered
        self.assertEqual(len(self.tracker.objects), 0)
    
    def test_tracking_consistency(self):
        """Test that objects maintain IDs across frames"""
        # Frame 1: One object
        objects = self.tracker.update([(100, 100, 20, 20)])
        first_id = list(objects.keys())[0]
        
        # Frame 2: Same object moved slightly
        objects = self.tracker.update([(105, 105, 20, 20)])
        second_id = list(objects.keys())[0]
        
        # Should have same ID
        self.assertEqual(first_id, second_id)


class TestPeopleCounter(unittest.TestCase):
    """Test cases for PeopleCounter"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.counter = PeopleCounter(line_position=0.5)
    
    def test_initialization(self):
        """Test counter initialization"""
        self.assertEqual(self.counter.entry_count, 0)
        self.assertEqual(self.counter.exit_count, 0)
    
    def test_line_position_calculation(self):
        """Test line position calculation"""
        frame_height = 480
        line_y = self.counter.set_line_position(frame_height)
        
        self.assertEqual(line_y, 240)  # 50% of 480
    
    def test_check_line_crossing(self):
        """Test line crossing detection"""
        line_y = 240
        
        # Crossing from top to bottom
        self.assertTrue(self.counter._check_line_crossing(230, 250, line_y))
        
        # Crossing from bottom to top
        self.assertTrue(self.counter._check_line_crossing(250, 230, line_y))
        
        # Not crossing
        self.assertFalse(self.counter._check_line_crossing(230, 235, line_y))
        self.assertFalse(self.counter._check_line_crossing(250, 255, line_y))
    
    def test_determine_direction(self):
        """Test direction determination"""
        line_y = 240
        
        # Downward movement (entry)
        direction = self.counter._determine_direction(230, 250, line_y)
        self.assertEqual(direction, "down")
        
        # Upward movement (exit)
        direction = self.counter._determine_direction(250, 230, line_y)
        self.assertEqual(direction, "up")
    
    def test_entry_counting(self):
        """Test entry counting"""
        from collections import OrderedDict
        
        line_y = 240
        
        # Simulate object moving downward across line
        objects = OrderedDict()
        objects[0] = ((100, 230), (90, 220, 20, 20))
        
        # First update - object above line
        self.counter.update(objects, line_y)
        self.assertEqual(self.counter.entry_count, 0)
        
        # Second update - object below line
        objects[0] = ((100, 250), (90, 240, 20, 20))
        self.counter.update(objects, line_y)
        
        self.assertEqual(self.counter.entry_count, 1)
        self.assertEqual(self.counter.exit_count, 0)
    
    def test_exit_counting(self):
        """Test exit counting"""
        from collections import OrderedDict
        
        line_y = 240
        
        # Simulate object moving upward across line
        objects = OrderedDict()
        objects[0] = ((100, 250), (90, 240, 20, 20))
        
        # First update - object below line
        self.counter.update(objects, line_y)
        self.assertEqual(self.counter.exit_count, 0)
        
        # Second update - object above line
        objects[0] = ((100, 230), (90, 220, 20, 20))
        self.counter.update(objects, line_y)
        
        self.assertEqual(self.counter.exit_count, 1)
        self.assertEqual(self.counter.entry_count, 0)
    
    def test_no_double_counting(self):
        """Test that objects are not counted twice"""
        from collections import OrderedDict
        
        line_y = 240
        
        # Object crosses line
        objects = OrderedDict()
        objects[0] = ((100, 230), (90, 220, 20, 20))
        self.counter.update(objects, line_y)
        
        objects[0] = ((100, 250), (90, 240, 20, 20))
        self.counter.update(objects, line_y)
        
        self.assertEqual(self.counter.entry_count, 1)
        
        # Object crosses back
        objects[0] = ((100, 230), (90, 220, 20, 20))
        self.counter.update(objects, line_y)
        
        # Should not be counted again
        self.assertEqual(self.counter.entry_count, 1)
    
    def test_get_statistics(self):
        """Test statistics generation"""
        self.counter.entry_count = 10
        self.counter.exit_count = 5
        
        stats = self.counter.get_statistics()
        
        self.assertEqual(stats['entry_count'], 10)
        self.assertEqual(stats['exit_count'], 5)
        self.assertEqual(stats['total_crossings'], 15)
        self.assertEqual(stats['current_inside'], 5)
    
    def test_reset_counts(self):
        """Test counter reset"""
        self.counter.entry_count = 10
        self.counter.exit_count = 5
        
        self.counter.reset_counts()
        
        self.assertEqual(self.counter.entry_count, 0)
        self.assertEqual(self.counter.exit_count, 0)


class TestIntegration(unittest.TestCase):
    """Integration tests"""
    
    def test_tracker_counter_integration(self):
        """Test tracker and counter working together"""
        tracker = CentroidTracker()
        counter = PeopleCounter()
        line_y = 240
        
        # Simulate a person walking downward across the line
        frames = [
            [(100, 200, 20, 20)],  # Above line
            [(100, 220, 20, 20)],  # Moving down
            [(100, 245, 20, 20)],  # Crossed line
            [(100, 260, 20, 20)],  # Below line
        ]
        
        for rects in frames:
            objects = tracker.update(rects)
            counter.update(objects, line_y)
        
        # Should count one entry
        self.assertEqual(counter.entry_count, 1)
        self.assertEqual(counter.exit_count, 0)


if __name__ == '__main__':
    unittest.main()
