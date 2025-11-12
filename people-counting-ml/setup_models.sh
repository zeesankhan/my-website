#!/bin/bash

# Setup script for downloading pre-trained models

echo "=========================================="
echo "People Counting System - Model Setup"
echo "=========================================="
echo ""

# Create models directory if it doesn't exist
mkdir -p models
cd models

echo "Choose which model to download:"
echo "1) MobileNet SSD (Recommended - Fast, ~23MB)"
echo "2) YOLOv3 (Better accuracy - Slow, ~237MB)"
echo "3) Both"
echo ""
read -p "Enter choice (1-3): " choice

download_mobilenet() {
    echo ""
    echo "[INFO] Downloading MobileNet SSD model..."
    
    # Download prototxt
    if [ ! -f "MobileNetSSD_deploy.prototxt" ]; then
        echo "[INFO] Downloading prototxt file..."
        wget -q --show-progress https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/MobileNetSSD_deploy.prototxt
        echo "[SUCCESS] Prototxt downloaded"
    else
        echo "[INFO] Prototxt already exists"
    fi
    
    # Download caffemodel
    if [ ! -f "MobileNetSSD_deploy.caffemodel" ]; then
        echo "[INFO] Downloading caffemodel file..."
        wget -q --show-progress https://github.com/chuanqi305/MobileNet-SSD/raw/master/MobileNetSSD_deploy.caffemodel
        echo "[SUCCESS] Caffemodel downloaded"
    else
        echo "[INFO] Caffemodel already exists"
    fi
    
    echo "[SUCCESS] MobileNet SSD setup complete!"
}

download_yolo() {
    echo ""
    echo "[INFO] Downloading YOLOv3 model..."
    
    # Download config
    if [ ! -f "yolov3.cfg" ]; then
        echo "[INFO] Downloading config file..."
        wget -q --show-progress https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg
        echo "[SUCCESS] Config downloaded"
    else
        echo "[INFO] Config already exists"
    fi
    
    # Download weights
    if [ ! -f "yolov3.weights" ]; then
        echo "[INFO] Downloading weights file (237 MB - this may take a while)..."
        wget -q --show-progress https://pjreddie.com/media/files/yolov3.weights
        echo "[SUCCESS] Weights downloaded"
    else
        echo "[INFO] Weights already exist"
    fi
    
    # Download class names
    if [ ! -f "coco.names" ]; then
        echo "[INFO] Downloading class names..."
        wget -q --show-progress https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names
        echo "[SUCCESS] Class names downloaded"
    else
        echo "[INFO] Class names already exist"
    fi
    
    echo "[SUCCESS] YOLOv3 setup complete!"
}

case $choice in
    1)
        download_mobilenet
        ;;
    2)
        download_yolo
        ;;
    3)
        download_mobilenet
        download_yolo
        ;;
    *)
        echo "[ERROR] Invalid choice"
        exit 1
        ;;
esac

cd ..

echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "You can now run the people counter:"
echo "  python people_counter.py -i <video_file>"
echo ""
