
import streamlit as st
import pandas as pd
import plotly.express as px
import subprocess
import sys
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
REPORT_DIR = BASE_DIR / "reports"

INPUT_VIDEO = INPUT_DIR / "test_video.mp4"
OUTPUT_VIDEO = OUTPUT_DIR / "vehicle_counted_video.mp4"

CROSSINGS_CSV = REPORT_DIR / "vehicle_crossings.csv"
SUMMARY_CSV = REPORT_DIR / "vehicle_summary.csv"

INPUT_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="YOLO Traffic Analytics",
    page_icon="🚗",
    layout="wide"
)


# ==========================================
# CUSTOM CSS - LIGHT PROFESSIONAL THEME
# ==========================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #F4F7FB;
    color: #1E293B;
}

/* Main content */
.block-container {
    padding-top: 2.5rem;
    padding-bottom: 2rem;
}

/* Header */
.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #2563EB;
    letter-spacing: -0.8px;
}

.subtitle {
    color: #64748B;
    font-size: 15px;
    margin-top: 5px;
}

/* Section titles */
.section-title {
    color: #2563EB;
    font-size: 22px;
    font-weight: 700;
    margin-bottom: 15px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}

[data-testid="stMetricLabel"] {
    color: #64748B;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #2563EB;
    font-weight: 800;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    border-radius: 8px;
    font-weight: 600;
    transition: all 0.2s ease;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background-color: #FFFFFF;
    border: 1px dashed #CBD5E1;
    border-radius: 12px;
    padding: 15px;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #E2E8F0;
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #E2E8F0;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">YOLO VIDEO DETECTION</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent Traffic Monitoring | YOLO11n + ByteTrack'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("⚙️ Configuration")

    st.success("YOLO11n Model Loaded by Processing Engine")

    st.write("**Detection Model:** YOLO11n")
    st.write("**Tracking Algorithm:** ByteTrack")
    st.write("**Counting System:** Virtual Line")
    st.write("**Framework:** OpenCV + Ultralytics")

    st.divider()

    st.caption("YOLO Video Detection Project")
    st.caption("Computer Vision & AI")

# ==========================================
# VIDEO UPLOAD
# ==========================================

st.markdown(
    '<div class="section-title">1. Video Input</div>',
    unsafe_allow_html=True
)

uploaded_video = st.file_uploader(
    "Upload your traffic video",
    type=["mp4", "avi", "mov"],
    help="Select a video from your computer."
)

if uploaded_video is not None:

    st.success(f"Video selected: {uploaded_video.name}")

    st.video(uploaded_video)

    st.divider()

    # ======================================
    # PROCESSING
    # ======================================

    st.markdown(
        '<div class="section-title">2. Video Processing</div>',
        unsafe_allow_html=True
    )

    if st.button(
        "🚀 Start YOLO Detection & Counting",
        type="primary",
        use_container_width=True
    ):

        # Save uploaded video
        INPUT_VIDEO.write_bytes(uploaded_video.getvalue())

        # Remove previous results to avoid showing stale reports
        for path in [OUTPUT_VIDEO, CROSSINGS_CSV, SUMMARY_CSV]:
            if path.exists():
                path.unlink()

        st.info("Processing video with YOLO11n and ByteTrack...")

        try:

            with st.spinner(
                "Detecting, tracking and counting vehicles..."
            ):

                process = subprocess.run(
                    [sys.executable, "video_vehicle_counter.py"],
                    cwd=BASE_DIR,
                    capture_output=True,
                    text=True
                )

            if process.returncode == 0:

                if not all(
                    path.exists()
                    for path in [OUTPUT_VIDEO, CROSSINGS_CSV, SUMMARY_CSV]
                ):
                    st.error("Processing finished, but some output files are missing.")
                    st.code(process.stdout)

                else:

                    st.session_state["processing_success"] = True
                    st.session_state["processing_log"] = process.stdout

                    st.success("Video processing completed successfully!")

            else:

                st.error("An error occurred during processing.")
                st.code(process.stderr)

        except Exception as error:

            st.error(f"Processing error: {error}")

# ==========================================
# RESULTS DASHBOARD
# ==========================================

if st.session_state.get("processing_success", False):

    st.divider()

    st.markdown(
        '<div class="section-title">3. Traffic Analytics</div>',
        unsafe_allow_html=True
    )

    summary = pd.read_csv(SUMMARY_CSV)

    metrics = dict(
        zip(summary["metric"], summary["value"])
    )

    total = int(metrics["Total vehicles"])
    cars = int(metrics["Cars"])
    buses = int(metrics["Buses"])
    trucks = int(metrics["Trucks"])
    motorcycles = int(metrics["Motorcycles"])

    up = int(metrics["UP direction"])
    down = int(metrics["DOWN direction"])

    processing_time = float(
        metrics["Processing time (seconds)"]
    )

    processing_fps = float(metrics["Processing FPS"])

    # KPI CARDS

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Vehicles", total)
    col2.metric("Cars", cars)
    col3.metric("UP Direction", up)
    col4.metric("DOWN Direction", down)

    col1, col2, col3 = st.columns(3)

    col1.metric("Processing FPS", processing_fps)
    col2.metric("Processing Time", f"{processing_time:.2f} s")
    col3.metric("Processed Frames", int(metrics["Processed frames"]))

    st.divider()

    # ======================================
    # CHARTS
    # ======================================

    st.markdown("### Vehicle Distribution")

    chart_col1, chart_col2 = st.columns(2)

    vehicle_data = pd.DataFrame({
        "Vehicle": ["Cars", "Buses", "Trucks", "Motorcycles"],
        "Count": [cars, buses, trucks, motorcycles]
    })

    with chart_col1:

        fig = px.bar(
            vehicle_data,
            x="Vehicle",
            y="Count",
            title="Vehicles by Category",
            template="plotly_white",
            color="Vehicle"
        )

        st.plotly_chart(fig, use_container_width=True)

    with chart_col2:

        direction_data = pd.DataFrame({
            "Direction": ["UP", "DOWN"],
            "Count": [up, down]
        })

        fig = px.pie(
            direction_data,
            names="Direction",
            values="Count",
            title="Traffic Direction Distribution",
            template="plotly_white",
            hole=0.45
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ======================================
    # PROCESSED VIDEO
    # ======================================

    st.markdown("### Processed Video")

    st.video(str(OUTPUT_VIDEO))

    with open(OUTPUT_VIDEO, "rb") as video_file:

        st.download_button(
            "⬇️ Download Processed Video",
            data=video_file.read(),
            file_name="vehicle_counted_video.mp4",
            mime="video/mp4",
            use_container_width=True
        )

    st.divider()

    # ======================================
    # CSV REPORTS
    # ======================================

    st.markdown("### Reports & Data")

    crossings = pd.read_csv(CROSSINGS_CSV)

    st.write("**Vehicle Crossing History**")

    st.dataframe(
        crossings,
        use_container_width=True
    )

    report_col1, report_col2 = st.columns(2)

    with report_col1:

        st.download_button(
            "⬇️ Download Crossings CSV",
            data=CROSSINGS_CSV.read_bytes(),
            file_name="vehicle_crossings.csv",
            mime="text/csv",
            use_container_width=True
        )

    with report_col2:

        st.download_button(
            "⬇️ Download Summary CSV",
            data=SUMMARY_CSV.read_bytes(),
            file_name="vehicle_summary.csv",
            mime="text/csv",
            use_container_width=True
        )

    with st.expander("View Processing Log"):

        st.code(
            st.session_state.get("processing_log", ""),
            language="text"
        )

else:

    st.info(
        "Upload a video and start processing to display "
        "traffic analytics and detection results."
    )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "YOLO Video Detection | YOLO11n | ByteTrack | OpenCV | Streamlit"
)
