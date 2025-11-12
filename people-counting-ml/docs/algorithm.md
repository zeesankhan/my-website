# Algorithm Documentation

## Overview

The People Counting System uses a multi-stage pipeline combining deep learning-based object detection with classical computer vision tracking algorithms.

## Pipeline Stages

### 1. Person Detection

#### MobileNet SSD
- **Architecture**: Single Shot Detector with MobileNet backbone
- **Input**: 300x300 RGB image
- **Output**: Bounding boxes with confidence scores
- **Advantages**: Fast, lightweight, suitable for real-time
- **Disadvantages**: Lower accuracy compared to YOLO

**Process:**
1. Resize frame to 300x300
2. Normalize pixel values (mean subtraction)
3. Forward pass through network
4. Filter detections by confidence threshold
5. Extract person class detections (class ID 15)

#### YOLO (You Only Look Once)
- **Architecture**: Single-stage detector with Darknet-53 backbone
- **Input**: 416x416 RGB image
- **Output**: Bounding boxes with class probabilities
- **Advantages**: Higher accuracy, better with small objects
- **Disadvantages**: Slower, requires more memory

**Process:**
1. Resize frame to 416x416
2. Normalize pixel values (0-1 range)
3. Forward pass through network
4. Apply Non-Maximum Suppression (NMS)
5. Filter person class detections (class ID 0 in COCO)

### 2. Centroid Tracking

The centroid tracking algorithm maintains object identity across frames without complex appearance models.

#### Algorithm Steps

**Initialization:**
- `objects`: Dictionary mapping object IDs to centroids
- `disappeared`: Counter for frames since last seen
- `next_object_id`: Auto-incrementing ID counter

**Update Process:**

1. **Calculate Centroids**
   ```
   For each bounding box (x, y, w, h):
       centroid_x = x + w/2
       centroid_y = y + h/2
   ```

2. **Handle Empty Detections**
   - Increment disappeared counter for all tracked objects
   - Deregister objects exceeding max_disappeared threshold

3. **Handle New Detections**
   - If no objects tracked: Register all detections
   - If objects exist: Perform matching

4. **Centroid Matching**
   ```
   For each tracked object and new detection:
       Calculate Euclidean distance between centroids
       
   Create distance matrix D[i,j]:
       D[i,j] = distance(tracked_i, detection_j)
       
   Match using minimum distance:
       For each row (tracked object):
           Find column (detection) with minimum distance
           If distance < max_distance:
               Update object position
               Reset disappeared counter
   ```

5. **Handle Unmatched**
   - Unmatched tracked objects: Increment disappeared
   - Unmatched detections: Register as new objects

#### Mathematical Foundation

**Euclidean Distance:**
```
d = sqrt((x2 - x1)² + (y2 - y1)²)
```

**Matching Criteria:**
- Distance must be < `max_distance` (default: 50 pixels)
- Greedy matching: Smallest distances matched first
- One-to-one correspondence enforced

### 3. Line Crossing Detection

#### Counting Line
- Horizontal line at configurable position (default: 50% of frame height)
- Acts as virtual boundary for entry/exit detection

#### Crossing Detection Algorithm

**For each tracked object:**

1. **Store Position History**
   ```python
   history = [centroid_1, centroid_2, ..., centroid_n]
   # Keep last 10 positions for efficiency
   ```

2. **Check Line Crossing**
   ```python
   prev_y = history[-2][1]  # Previous Y position
   curr_y = history[-1][1]  # Current Y position
   
   crossed = (prev_y < line_y <= curr_y) or (prev_y > line_y >= curr_y)
   ```

3. **Determine Direction**
   ```python
   if prev_y < line_y and curr_y >= line_y:
       direction = "down"  # Entry
       entry_count += 1
   
   elif prev_y > line_y and curr_y <= line_y:
       direction = "up"    # Exit
       exit_count += 1
   ```

4. **Prevent Double Counting**
   - Mark object as counted after first crossing
   - Ignore subsequent crossings by same object ID

#### Edge Cases Handled

1. **Rapid Movement**: Object crosses line in single frame
2. **Oscillation**: Object moves back and forth near line
3. **Occlusion**: Object temporarily disappears near line
4. **Multiple Objects**: Simultaneous crossings

### 4. Visualization

#### Components Drawn

1. **Counting Line**
   - Yellow horizontal line
   - Label indicating "Counting Line"

2. **Bounding Boxes**
   - Colored rectangles around detected persons
   - Unique color per object ID

3. **Centroids**
   - Small circles at object centers
   - Used for tracking visualization

4. **Object IDs**
   - Text labels above bounding boxes
   - Maintains consistency across frames

5. **Statistics Overlay**
   - Semi-transparent black background
   - Real-time counts and FPS

6. **Crossing Events**
   - Green circle for entries
   - Red circle for exits
   - Displayed for 30 frames after crossing

## Performance Optimization

### Frame Skipping
```python
if frame_count % skip_frames != 0:
    continue  # Skip processing
```
- Reduces computational load
- Trade-off: May miss fast-moving objects

### Detection Optimization
- Resize frames before detection
- Use GPU acceleration if available
- Batch processing for multiple frames

### Tracking Optimization
- Limit centroid history (last 10 positions)
- Remove old tracked objects
- Use efficient distance calculations (scipy.spatial.distance)

## Accuracy Considerations

### Factors Affecting Accuracy

1. **Camera Angle**
   - Best: Top-down or slightly angled
   - Avoid: Extreme angles causing occlusion

2. **Lighting**
   - Consistent lighting improves detection
   - Shadows can cause false detections

3. **Crowd Density**
   - Sparse: High accuracy
   - Dense: Occlusions reduce accuracy

4. **Object Speed**
   - Slow movement: Better tracking
   - Fast movement: May lose tracking

### Improving Accuracy

1. **Adjust Confidence Threshold**
   - Lower: More detections, more false positives
   - Higher: Fewer false positives, may miss objects

2. **Tune Tracking Parameters**
   - `max_disappeared`: Higher for slow videos
   - `max_distance`: Adjust based on object speed

3. **Line Position**
   - Place where people are clearly visible
   - Avoid areas with frequent occlusions

4. **Model Selection**
   - MobileNet SSD: Fast, good for real-time
   - YOLO: More accurate, better for offline processing

## Mathematical Formulas

### Centroid Calculation
```
centroid_x = x + width/2
centroid_y = y + height/2
```

### Euclidean Distance
```
distance = √[(x₂ - x₁)² + (y₂ - y₁)²]
```

### Intersection over Union (IoU)
```
IoU = Area of Overlap / Area of Union
```

### Non-Maximum Suppression
```
For each detection d:
    If confidence(d) > threshold:
        For each other detection d':
            If IoU(d, d') > nms_threshold:
                Remove d' if confidence(d) > confidence(d')
```

## Algorithm Complexity

### Time Complexity
- **Detection**: O(1) per frame (fixed network size)
- **Tracking**: O(n × m) where n = tracked objects, m = new detections
- **Counting**: O(n) where n = tracked objects

### Space Complexity
- **Tracking**: O(n) where n = number of tracked objects
- **History**: O(n × h) where h = history length (10)

## References

1. Howard, A. G., et al. (2017). "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications"
2. Redmon, J., & Farhadi, A. (2018). "YOLOv3: An Incremental Improvement"
3. Bewley, A., et al. (2016). "Simple Online and Realtime Tracking"
4. Rosebrock, A. (2018). "Simple object tracking with OpenCV"
