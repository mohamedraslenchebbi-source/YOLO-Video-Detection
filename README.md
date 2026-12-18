# YOLO Video Detection
### Intelligent Traffic Monitoring & Vehicle Analytics | YOLO11n + ByteTrack

An AI-powered traffic monitoring system designed to detect, track, classify, and count vehicles in video footage. Built with **YOLO11n, ByteTrack, OpenCV, and Streamlit**, the application transforms traffic videos into structured vehicle analytics through an interactive dashboard.

---

## Project Overview

YOLO Video Detection is a computer vision project that automates vehicle monitoring and traffic analysis.

The system processes uploaded videos, detects vehicles, assigns tracking IDs, identifies virtual line crossings, and calculates directional vehicle counts.

An interactive Streamlit dashboard provides visual analytics, processed video playback, and downloadable CSV reports.

## Key Features

- **Vehicle Detection:** Real-time object detection using YOLO11n.
- **Multi-Object Tracking:** Persistent vehicle tracking using ByteTrack.
- **Vehicle Classification:** Identification of cars, buses, trucks, and motorcycles.
- **Virtual Line Crossing:** Detection of vehicle movements across a predefined counting line.
- **Directional Counting:** Separate vehicle counts for UP and DOWN directions.
- **Object Identification:** Bounding boxes, class labels, and tracking IDs.
- **Video Annotation:** Generation of processed videos with detection and tracking visualizations.
- **Data Export:** Automatic generation of CSV reports.
- **Interactive Dashboard:** Traffic statistics, charts, and performance metrics using Streamlit.
- **Video Upload:** Process different traffic videos directly through the application.

## System Architecture

The processing pipeline consists of seven main stages:

1. **Video Input:** Upload a traffic video.
2. **Object Detection:** Detect vehicles using YOLO11n.
3. **Object Tracking:** Assign and maintain vehicle IDs using ByteTrack.
4. **Line Crossing Detection:** Monitor vehicle positions relative to a virtual counting line.
5. **Vehicle Counting:** Calculate total and directional crossing events.
6. **Report Generation:** Export vehicle statistics and crossing events to CSV files.
7. **Dashboard Visualization:** Display results through an interactive Streamlit interface.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLO11n | Vehicle detection |
| ByteTrack | Multi-object tracking |
| OpenCV | Video processing and annotation |
| Streamlit | Interactive dashboard |
| Pandas | Data processing and CSV reports |
| Plotly | Interactive charts |

## Project Structure

```text
YOLO-Video-Detection/
│
├── app.py
├── video_detector.py
├── video_tracker.py
├── video_vehicle_counter.py
│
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
    ├── input_video.png
    ├── vehicle_analysis.png
    └── vehicle_detection_video2.png
```

## Project Screenshots

### 1. Interactive Dashboard

Overview of the traffic monitoring dashboard, displaying vehicle statistics and analytical visualizations.

![Dashboard Overview](images/dashboard_overview.png)

### 2. Input Video

Original traffic video uploaded for processing.

![Input Video](images/input_video.png)

### 3. Vehicle Detection, Tracking & Counting

Vehicle detection with bounding boxes, class labels, tracking IDs, and virtual line-based counting.

![Vehicle Analysis](images/vehicle_analysis.png)

### 4. Detection on a Second Video

Additional detection results demonstrating the system on another traffic video.

![Vehicle Detection Video 2](images/vehicle_detection_video2.png)

## Installation

Clone the repository:

```bash
git clone https://github.com/mohamedraslenchebbi-source/YOLO-Video-Detection.git

cd YOLO-Video-Detection
```

Create and activate a virtual environment:

```bash
python -m venv venv

source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

**Model Weights**

Download the YOLO11n model weights (`yolo11n.pt`) and place the file in the project root directory.

## Usage

Launch the Streamlit application:

```bash
streamlit run app.py
```

Then:

1. Open the application in your browser.
2. Upload a traffic video.
3. Start the processing pipeline.
4. Visualize vehicle detection and tracking results.
5. Explore vehicle counting statistics and directional analytics.
6. Download the processed video and CSV reports.

## Generated Outputs

The application generates the following results:

**Processed Videos**
- `output/detected_video.mp4`
- `output/tracked_video.mp4`
- `output/vehicle_counted_video.mp4`

**CSV Reports**
- `reports/vehicle_crossings.csv` — Individual vehicle crossing events.
- `reports/vehicle_summary.csv` — Aggregated traffic statistics and processing metrics.

## Performance Metrics

The application provides several processing and traffic analytics indicators:

- Total vehicles counted.
- Vehicle counts by category.
- UP and DOWN directional counts.
- Number of processed frames.
- Processing time.
- Processing FPS.

## Future Improvements

- Improve vehicle counting accuracy in challenging traffic conditions.
- Optimize tracking performance in crowded scenes.
- Add configurable virtual counting lines.
- Support additional vehicle categories.
- Extend traffic analytics with speed estimation and congestion monitoring.

## Author

**Mohamed Raslen Chebbi**

Mechatronics & R&D Engineer | Robotics | AI & Intelligent Systems

GitHub: [mohamedraslenchebbi-source](https://github.com/mohamedraslenchebbi-source)

---

*This project was developed as a practical application of deep learning, computer vision, object tracking, and intelligent traffic monitoring.*