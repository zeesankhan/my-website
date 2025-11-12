#!/usr/bin/env python3
"""
People Counting System - Main Application
Detects, tracks, and counts people entering and exiting through a defined line
"""

import cv2
import argparse
import time
import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from detector import PersonDetector
from tracker import CentroidTracker
from counter import PeopleCounter
from visualizer import Visualizer
from config import *


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="People Counting System using Computer Vision"
    )
    
    parser.add_argument(
        "-i", "--input",
        required=True,
        help="Path to input video file or camera index (0 for webcam)"
    )
    
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Path to output video file (optional)"
    )
    
    parser.add_argument(
        "-m", "--model",
        default="mobilenet_ssd",
        choices=["mobilenet_ssd", "yolo"],
        help="Detection model to use"
    )
    
    parser.add_argument(
        "-c", "--confidence",
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help="Minimum confidence threshold for detection"
    )
    
    parser.add_argument(
        "-l", "--line-position",
        type=float,
        default=LINE_POSITION,
        help="Position of counting line (0.0 to 1.0)"
    )
    
    parser.add_argument(
        "-s", "--skip-frames",
        type=int,
        default=1,
        help="Number of frames to skip for faster processing"
    )
    
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable video display (useful for headless systems)"
    )
    
    return parser.parse_args()


def main():
    """Main application logic"""
    
    # Parse arguments
    args = parse_arguments()
    
    print("[INFO] Starting People Counting System...")
    print(f"[INFO] Model: {args.model}")
    print(f"[INFO] Confidence Threshold: {args.confidence}")
    print(f"[INFO] Line Position: {args.line_position}")
    
    # Initialize components
    try:
        detector = PersonDetector(model_type=args.model)
        tracker = CentroidTracker()
        counter = PeopleCounter(line_position=args.line_position)
        visualizer = Visualizer()
    except Exception as e:
        print(f"[ERROR] Failed to initialize components: {e}")
        return
    
    # Open video source
    if args.input.isdigit():
        video_source = int(args.input)
        print(f"[INFO] Using camera {video_source}")
    else:
        video_source = args.input
        print(f"[INFO] Opening video file: {video_source}")
    
    cap = cv2.VideoCapture(video_source)
    
    if not cap.isOpened():
        print(f"[ERROR] Could not open video source: {video_source}")
        return
    
    # Get video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    if fps == 0:
        fps = 30  # Default FPS if not available
    
    print(f"[INFO] Video properties: {frame_width}x{frame_height} @ {fps} FPS")
    
    # Calculate counting line position
    line_y = counter.set_line_position(frame_height)
    print(f"[INFO] Counting line at Y={line_y}")
    
    # Initialize video writer if output is specified
    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*OUTPUT_VIDEO_CODEC)
        writer = cv2.VideoWriter(args.output, fourcc, fps, (frame_width, frame_height))
        print(f"[INFO] Writing output to: {args.output}")
    
    # Performance tracking
    frame_count = 0
    start_time = time.time()
    fps_counter = 0
    fps_start = time.time()
    current_fps = 0
    
    # Crossing event tracking (for visualization)
    crossing_events = []
    event_duration = 30  # frames
    
    print("[INFO] Processing video... Press 'q' to quit")
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("[INFO] End of video stream")
                break
            
            frame_count += 1
            
            # Skip frames if specified
            if frame_count % args.skip_frames != 0:
                continue
            
            # Detect persons
            detections = detector.detect(frame)
            
            # Update tracker
            objects = tracker.update(detections)
            
            # Update counter
            entry_count, exit_count, new_crossings = counter.update(objects, line_y)
            
            # Add new crossing events
            for crossing in new_crossings:
                crossing_events.append({
                    'centroid': crossing[2],
                    'type': crossing[1],
                    'frame': frame_count
                })
            
            # Draw visualizations
            frame = visualizer.draw_counting_line(frame, line_y)
            frame = visualizer.draw_detections(frame, objects)
            
            # Draw crossing events
            for event in crossing_events[:]:
                if frame_count - event['frame'] < event_duration:
                    frame = visualizer.draw_crossing_event(
                        frame,
                        event['centroid'],
                        event['type']
                    )
                else:
                    crossing_events.remove(event)
            
            # Calculate FPS
            fps_counter += 1
            if fps_counter >= 10:
                current_fps = fps_counter / (time.time() - fps_start)
                fps_counter = 0
                fps_start = time.time()
            
            # Draw statistics
            frame = visualizer.draw_statistics(frame, entry_count, exit_count, current_fps)
            
            # Write frame to output video
            if writer:
                writer.write(frame)
            
            # Display frame
            if not args.no_display:
                cv2.imshow("People Counting System", frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("[INFO] Quit requested by user")
                    break
                elif key == ord('r'):
                    print("[INFO] Resetting counters")
                    counter.reset_counts()
    
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
    
    finally:
        # Calculate final statistics
        elapsed_time = time.time() - start_time
        avg_fps = frame_count / elapsed_time if elapsed_time > 0 else 0
        
        # Print final statistics
        print("\n" + "="*50)
        print("FINAL STATISTICS")
        print("="*50)
        stats = counter.get_statistics()
        print(f"Total Entries: {stats['entry_count']}")
        print(f"Total Exits: {stats['exit_count']}")
        print(f"Current Inside: {stats['current_inside']}")
        print(f"Total Crossings: {stats['total_crossings']}")
        print(f"Frames Processed: {frame_count}")
        print(f"Average FPS: {avg_fps:.2f}")
        print(f"Total Time: {elapsed_time:.2f} seconds")
        print("="*50)
        
        # Save statistics to file
        output_dir = "output"
        os.makedirs(output_dir, exist_ok=True)
        
        stats_file = os.path.join(output_dir, "statistics.txt")
        with open(stats_file, 'w') as f:
            f.write("People Counting System - Statistics\n")
            f.write("="*50 + "\n")
            f.write(f"Total Entries: {stats['entry_count']}\n")
            f.write(f"Total Exits: {stats['exit_count']}\n")
            f.write(f"Current Inside: {stats['current_inside']}\n")
            f.write(f"Total Crossings: {stats['total_crossings']}\n")
            f.write(f"Frames Processed: {frame_count}\n")
            f.write(f"Average FPS: {avg_fps:.2f}\n")
            f.write(f"Total Time: {elapsed_time:.2f} seconds\n")
        
        print(f"[INFO] Statistics saved to: {stats_file}")
        
        # Cleanup
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        print("[INFO] Application terminated successfully")


if __name__ == "__main__":
    main()
