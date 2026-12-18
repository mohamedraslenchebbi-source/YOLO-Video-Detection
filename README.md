# YOLO Video Detection
### Intelligent Traffic Monitoring using YOLO11n and ByteTrack

An AI-powered traffic monitoring application that detects, tracks, and counts vehicles in video footage using YOLO11n, ByteTrack, OpenCV, and Streamlit.

## Project Overview

This project provides an automated traffic analysis pipeline. Users can upload a traffic video, process it through an object detection and tracking system, and visualize vehicle counting results through an interactive dashboard.

## Key Features

- Vehicle detection using YOLO11n.
- Multi-object tracking using ByteTrack.
- Vehicle counting based on virtual line crossing.
- Directional counting (UP and DOWN).
- Vehicle classification: cars, buses, trucks, and motorcycles.
- Annotated video generation with bounding boxes and tracking IDs.
- CSV report generation.
- Interactive Streamlit analytics dashboard.
- Downloadable processed videos and reports.

## System Architecture

1. Video Input
2. YOLO11n Object Detection
3. ByteTrack Object Tracking
4. Virtual Line Crossing Detection
5. Directional Vehicle Counting
6. CSV Report Generation
7. Streamlit Dashboard Visualization

## Technologies Used

- Python
- YOLO11n (Ultralytics)
- ByteTrack
- OpenCV
- Streamlit
- Pandas
- Plotly

## Project Structure

```text
YOLO-Video-Detection/
│
├── app.py
├── video_detector.py
├── video_tracker.py
├── video_vehicle_counter.py
├── requirements.txt
├── .gitignore
├── README.md
│
├── input/
│   └── .gitkeep
│
├── output/
│   └── .gitkeep
│
├── reports/
│
└── images/
    ├── dashboard_overview.png
    ├── detection_results.png
    └── vehicle_counting.png
