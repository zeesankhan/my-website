# Usage Examples

This document provides detailed examples of how to use the People Counting System in various scenarios.

## Table of Contents
- [Basic Usage](#basic-usage)
- [Advanced Usage](#advanced-usage)
- [Configuration Examples](#configuration-examples)
- [Real-World Scenarios](#real-world-scenarios)
- [Troubleshooting](#troubleshooting)

## Basic Usage

### Example 1: Process a Video File

```bash
python people_counter.py -i data/mall_entrance.mp4
```

This will:
- Open the video file
- Display real-time processing window
- Show entry/exit counts
- Save statistics to `output/statistics.txt`

### Example 2: Use Webcam

```bash
python people_counter.py -i 0
```

Use your default webcam (index 0) as input. Press 'q' to quit.

### Example 3: Save Output Video

```bash
python people_counter.py -i data/store_entrance.mp4 -o output/processed_video.avi
```

Saves the processed video with all visualizations to the output directory.

## Advanced Usage

### Example 4: Use YOLO Model for Better Accuracy

```bash
python people_counter.py \
    -i data/crowded_scene.mp4 \
    -o output/result.avi \
    -m yolo \
    -c 0.5
```

- Uses YOLO instead of MobileNet SSD
- Sets confidence threshold to 0.5 (higher = fewer false positives)

### Example 5: Optimize for Speed

```bash
python people_counter.py \
    -i data/long_video.mp4 \
    -s 3 \
    --no-display
```

- Skips 2 out of every 3 frames (`-s 3`)
- Disables display for faster processing
- Useful for batch processing or headless servers

### Example 6: Custom Counting Line Position

```bash
python people_counter.py \
    -i data/entrance.mp4 \
    -l 0.3 \
    -o output/result.avi
```

- Places counting line at 30% from top of frame
- Useful when entrance is not centered

### Example 7: High Accuracy Configuration

```bash
python people_counter.py \
    -i data/important_event.mp4 \
    -m yolo \
    -c 0.6 \
    -s 1 \
    -o output/high_accuracy.avi
```

- YOLO model for better detection
- Higher confidence threshold (0.6)
- No frame skipping
- Saves output for verification

## Configuration Examples

### Example 8: Modify Detection Parameters

Edit `config.py`:

```python
# For crowded scenes
CONFIDENCE_THRESHOLD = 0.5  # Higher threshold
MAX_DISAPPEARED = 30        # Lower value for crowded scenes
MAX_DISTANCE = 40           # Tighter matching

# For sparse scenes
CONFIDENCE_THRESHOLD = 0.3  # Lower threshold
MAX_DISAPPEARED = 100       # Higher value for slow movement
MAX_DISTANCE = 80           # Looser matching
```

### Example 9: Customize Visualization

Edit `config.py`:

```python
# Minimal visualization
SHOW_TRACKING_INFO = False
SHOW_BOUNDING_BOXES = False

# Custom colors
LINE_COLOR = (255, 0, 0)    # Blue line
BOX_COLOR = (0, 0, 255)     # Red boxes
```

## Real-World Scenarios

### Scenario 1: Retail Store Entrance

**Setup:**
- Camera mounted above entrance
- Looking down at 45-degree angle
- Moderate foot traffic

**Command:**
```bash
python people_counter.py \
    -i rtsp://camera_ip/stream \
    -m mobilenet_ssd \
    -c 0.4 \
    -l 0.5 \
    -s 1
```

**Configuration (`config.py`):**
```python
CONFIDENCE_THRESHOLD = 0.4
MAX_DISAPPEARED = 50
MAX_DISTANCE = 50
LINE_POSITION = 0.5
```

### Scenario 2: Building Lobby (High Traffic)

**Setup:**
- Wide-angle camera
- High foot traffic
- Multiple people simultaneously

**Command:**
```bash
python people_counter.py \
    -i 0 \
    -m yolo \
    -c 0.5 \
    -l 0.4 \
    -s 1
```

**Configuration:**
```python
CONFIDENCE_THRESHOLD = 0.5
MAX_DISAPPEARED = 30
MAX_DISTANCE = 40
LINE_POSITION = 0.4
```

### Scenario 3: Event Entrance (Accuracy Critical)

**Setup:**
- Need accurate count for capacity management
- Can sacrifice speed for accuracy

**Command:**
```bash
python people_counter.py \
    -i data/event_entrance.mp4 \
    -m yolo \
    -c 0.6 \
    -s 1 \
    -o output/event_count.avi
```

**Configuration:**
```python
CONFIDENCE_THRESHOLD = 0.6
MAX_DISAPPEARED = 40
MAX_DISTANCE = 45
NMS_THRESHOLD = 0.3
```

### Scenario 4: Outdoor Area (Variable Lighting)

**Setup:**
- Outdoor camera
- Variable lighting conditions
- Need robust detection

**Command:**
```bash
python people_counter.py \
    -i rtsp://outdoor_camera/stream \
    -m yolo \
    -c 0.45 \
    -l 0.5
```

**Configuration:**
```python
CONFIDENCE_THRESHOLD = 0.45
MAX_DISAPPEARED = 60
MAX_DISTANCE = 60
```

### Scenario 5: Narrow Corridor

**Setup:**
- Single-file movement
- Clear view of people
- Fast processing needed

**Command:**
```bash
python people_counter.py \
    -i 0 \
    -m mobilenet_ssd \
    -c 0.35 \
    -l 0.5 \
    -s 2
```

**Configuration:**
```python
CONFIDENCE_THRESHOLD = 0.35
MAX_DISAPPEARED = 40
MAX_DISTANCE = 70
LINE_POSITION = 0.5
```

## Batch Processing

### Example 10: Process Multiple Videos

Create a bash script `batch_process.sh`:

```bash
#!/bin/bash

# Process all videos in data directory
for video in data/*.mp4; do
    filename=$(basename "$video" .mp4)
    echo "Processing $filename..."
    
    python people_counter.py \
        -i "$video" \
        -o "output/${filename}_processed.avi" \
        -m mobilenet_ssd \
        -c 0.4 \
        --no-display
    
    # Rename statistics file
    mv output/statistics.txt "output/${filename}_stats.txt"
done

echo "Batch processing complete!"
```

Run:
```bash
chmod +x batch_process.sh
./batch_process.sh
```

## Python API Usage

### Example 11: Use as Python Module

```python
import cv2
from src.detector import PersonDetector
from src.tracker import CentroidTracker
from src.counter import PeopleCounter
from src.visualizer import Visualizer

# Initialize components
detector = PersonDetector(model_type="mobilenet_ssd")
tracker = CentroidTracker()
counter = PeopleCounter(line_position=0.5)
visualizer = Visualizer()

# Open video
cap = cv2.VideoCapture("data/video.mp4")
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
line_y = counter.set_line_position(frame_height)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Process frame
    detections = detector.detect(frame)
    objects = tracker.update(detections)
    entry_count, exit_count, _ = counter.update(objects, line_y)
    
    # Visualize
    frame = visualizer.draw_counting_line(frame, line_y)
    frame = visualizer.draw_detections(frame, objects)
    frame = visualizer.draw_statistics(frame, entry_count, exit_count)
    
    cv2.imshow("Frame", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Get final statistics
stats = counter.get_statistics()
print(f"Total entries: {stats['entry_count']}")
print(f"Total exits: {stats['exit_count']}")
```

## Troubleshooting

### Issue 1: Low Detection Rate

**Solution:**
```bash
# Lower confidence threshold
python people_counter.py -i video.mp4 -c 0.3

# Or switch to YOLO
python people_counter.py -i video.mp4 -m yolo
```

### Issue 2: Too Many False Positives

**Solution:**
```bash
# Increase confidence threshold
python people_counter.py -i video.mp4 -c 0.6
```

### Issue 3: Lost Tracking in Crowded Scenes

**Solution:**
Edit `config.py`:
```python
MAX_DISAPPEARED = 30  # Reduce
MAX_DISTANCE = 40     # Reduce
```

### Issue 4: Slow Processing

**Solution:**
```bash
# Skip frames
python people_counter.py -i video.mp4 -s 3

# Use MobileNet instead of YOLO
python people_counter.py -i video.mp4 -m mobilenet_ssd
```

### Issue 5: Double Counting

**Solution:**
- Adjust line position away from areas where people linger
- Increase `MAX_DISTANCE` to maintain tracking better
- Ensure camera angle provides clear view of movement

## Performance Benchmarks

### MobileNet SSD
- **Speed**: ~30 FPS on CPU, ~100+ FPS on GPU
- **Accuracy**: Good for clear scenes
- **Best for**: Real-time applications, resource-constrained systems

### YOLO
- **Speed**: ~15 FPS on CPU, ~60+ FPS on GPU
- **Accuracy**: Excellent, especially for small objects
- **Best for**: Offline processing, accuracy-critical applications

## Tips for Best Results

1. **Camera Placement**
   - Mount camera high, looking down
   - Ensure clear view of counting line area
   - Avoid backlighting

2. **Line Position**
   - Place where people are clearly visible
   - Avoid areas where people stop or linger
   - Test different positions for your specific scene

3. **Lighting**
   - Ensure consistent lighting
   - Avoid shadows across counting line
   - Use additional lighting if needed

4. **Testing**
   - Always test with sample footage first
   - Verify counts manually for calibration
   - Adjust parameters based on results

5. **Performance**
   - Use frame skipping for long videos
   - Process offline for best accuracy
   - Use GPU acceleration when available
