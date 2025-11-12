# 🚶 People Counting System using Machine Learning

A real-time computer vision system that detects, tracks, and counts people entering and exiting through a defined area using deep learning and object tracking algorithms.

![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 🎯 Features

- **Real-time Person Detection**: Uses pre-trained deep learning models (MobileNet SSD or YOLO)
- **Object Tracking**: Implements centroid tracking algorithm for consistent tracking across frames
- **Entry/Exit Counting**: Accurately counts people crossing a virtual line in both directions
- **Visual Feedback**: Real-time visualization with bounding boxes, IDs, and statistics
- **Multiple Input Sources**: Supports video files and live camera feeds
- **Performance Optimized**: Frame skipping and efficient algorithms for real-time processing
- **Statistics Export**: Saves detailed counting statistics to file

## 🏗️ Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────────┐
│   Video     │────▶│   Person     │────▶│  Centroid   │────▶│   People     │
│   Input     │     │  Detection   │     │  Tracking   │     │   Counter    │
└─────────────┘     └──────────────┘     └─────────────┘     └──────────────┘
                           │                     │                    │
                           ▼                     ▼                    ▼
                    ┌──────────────────────────────────────────────────┐
                    │            Visualization & Output                │
                    └──────────────────────────────────────────────────┘
```

### Components

1. **Person Detector** (`src/detector.py`)
   - Supports MobileNet SSD and YOLO models
   - Detects people in each frame
   - Returns bounding boxes for detected persons

2. **Centroid Tracker** (`src/tracker.py`)
   - Tracks objects across frames using centroid distance
   - Assigns unique IDs to each person
   - Handles object disappearance and reappearance

3. **People Counter** (`src/counter.py`)
   - Monitors line crossing events
   - Determines direction of movement (entry/exit)
   - Maintains accurate counts

4. **Visualizer** (`src/visualizer.py`)
   - Draws bounding boxes and tracking IDs
   - Displays counting line and statistics
   - Shows real-time crossing events

## 📋 Requirements

- Python 3.7 or higher
- OpenCV 4.8+
- NumPy
- SciPy
- imutils

## 🚀 Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/people-counting-ml.git
   cd people-counting-ml
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download pre-trained models**

   **Option 1: MobileNet SSD (Recommended for beginners)**
   ```bash
   cd models
   
   # Download prototxt
   wget https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/MobileNetSSD_deploy.prototxt
   
   # Download caffemodel
   wget https://github.com/chuanqi305/MobileNet-SSD/raw/master/MobileNetSSD_deploy.caffemodel
   
   cd ..
   ```

   **Option 2: YOLO (Better accuracy, slower)**
   ```bash
   cd models
   
   # Download YOLOv3 config
   wget https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg
   
   # Download YOLOv3 weights (237 MB)
   wget https://pjreddie.com/media/files/yolov3.weights
   
   # Download COCO class names
   wget https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names
   
   cd ..
   ```

## 💻 Usage

### Basic Usage

**Process a video file:**
```bash
python people_counter.py -i data/sample_video.mp4
```

**Use webcam:**
```bash
python people_counter.py -i 0
```

**Save output video:**
```bash
python people_counter.py -i data/sample_video.mp4 -o output/result.avi
```

### Advanced Options

```bash
python people_counter.py \
    -i data/sample_video.mp4 \
    -o output/result.avi \
    -m mobilenet_ssd \
    -c 0.4 \
    -l 0.5 \
    -s 2
```

**Arguments:**
- `-i, --input`: Path to input video file or camera index (required)
- `-o, --output`: Path to output video file (optional)
- `-m, --model`: Detection model (`mobilenet_ssd` or `yolo`, default: `mobilenet_ssd`)
- `-c, --confidence`: Minimum confidence threshold (default: 0.4)
- `-l, --line-position`: Position of counting line, 0.0-1.0 (default: 0.5)
- `-s, --skip-frames`: Number of frames to skip for faster processing (default: 1)
- `--no-display`: Disable video display for headless systems

### Keyboard Controls

While the application is running:
- **'q'**: Quit the application
- **'r'**: Reset counters

## 📊 Output

The system provides:

1. **Real-time Display**
   - Live video with bounding boxes
   - Tracking IDs for each person
   - Counting line visualization
   - Entry/exit statistics overlay

2. **Statistics File** (`output/statistics.txt`)
   ```
   Total Entries: 45
   Total Exits: 38
   Current Inside: 7
   Total Crossings: 83
   Frames Processed: 1250
   Average FPS: 28.5
   ```

3. **Output Video** (if specified)
   - Processed video with all visualizations

## 🎓 How It Works

### 1. Person Detection
The system uses deep learning models to detect people in each frame:
- **MobileNet SSD**: Fast, lightweight, suitable for real-time applications
- **YOLO**: More accurate, requires more computational power

### 2. Centroid Tracking
Each detected person is tracked across frames using:
- Centroid calculation from bounding boxes
- Distance-based matching between frames
- Unique ID assignment for each person
- Handling of temporary occlusions

### 3. Line Crossing Detection
Counting is performed by:
- Defining a virtual horizontal line
- Monitoring centroid positions relative to the line
- Detecting when a person crosses the line
- Determining direction (up/down) to classify as entry/exit

### 4. Direction Classification
- **Entry**: Person moves downward across the line (top to bottom)
- **Exit**: Person moves upward across the line (bottom to top)

## 🔧 Configuration

Edit `config.py` to customize:

```python
# Detection settings
CONFIDENCE_THRESHOLD = 0.4  # Lower = more detections, more false positives
MAX_DISAPPEARED = 50        # Frames before deregistering lost objects
MAX_DISTANCE = 50           # Maximum distance for centroid matching

# Counting line
LINE_POSITION = 0.5         # 0.0 (top) to 1.0 (bottom)

# Visualization
SHOW_TRACKING_INFO = True
SHOW_BOUNDING_BOXES = True
```

## 📁 Project Structure

```
people-counting-ml/
├── src/
│   ├── __init__.py
│   ├── detector.py          # Person detection module
│   ├── tracker.py           # Centroid tracking algorithm
│   ├── counter.py           # Entry/exit counting logic
│   └── visualizer.py        # Visualization utilities
├── models/
│   ├── MobileNetSSD_deploy.prototxt
│   ├── MobileNetSSD_deploy.caffemodel
│   └── .gitkeep
├── data/
│   └── .gitkeep             # Place your test videos here
├── output/
│   └── .gitkeep             # Output videos and stats saved here
├── docs/
│   └── algorithm.md         # Detailed algorithm documentation
├── tests/
│   └── test_system.py       # Unit tests
├── people_counter.py        # Main application
├── config.py                # Configuration file
├── requirements.txt         # Python dependencies
├── .gitignore
└── README.md
```

## 🧪 Testing

Run the test suite:
```bash
python -m pytest tests/
```

Test with sample video:
```bash
# Download a sample video
wget https://sample-videos.com/video123/mp4/720/big_buck_bunny_720p_1mb.mp4 -O data/sample.mp4

# Run the counter
python people_counter.py -i data/sample.mp4 -o output/result.avi
```

## 🎯 Use Cases

- **Retail Analytics**: Count customers entering/exiting stores
- **Building Management**: Monitor occupancy levels
- **Event Management**: Track attendance at venues
- **Transportation**: Count passengers at stations
- **Security**: Monitor restricted area access
- **Smart Cities**: Pedestrian flow analysis

## 🚧 Limitations

- Works best with clear, unobstructed views
- Performance depends on video quality and lighting
- May have difficulty with very crowded scenes
- Requires proper camera positioning for accurate counting
- Occlusions can affect tracking accuracy

## 🔮 Future Enhancements

- [ ] Multi-line counting support
- [ ] Heat map generation
- [ ] Social distancing monitoring
- [ ] Age/gender classification
- [ ] Cloud deployment support
- [ ] REST API interface
- [ ] Real-time dashboard
- [ ] Database integration for historical data

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- MobileNet SSD implementation by [chuanqi305](https://github.com/chuanqi305/MobileNet-SSD)
- YOLO by [Joseph Redmon](https://pjreddie.com/darknet/yolo/)
- Centroid tracking algorithm inspired by PyImageSearch
- OpenCV community for excellent computer vision tools

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

## 📚 References

- [MobileNets: Efficient Convolutional Neural Networks](https://arxiv.org/abs/1704.04861)
- [You Only Look Once: Unified, Real-Time Object Detection](https://arxiv.org/abs/1506.02640)
- [Simple Online and Realtime Tracking](https://arxiv.org/abs/1602.00763)

---

**Made with ❤️ for the Computer Vision Community**
