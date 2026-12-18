
import cv2
import time
from pathlib import Path
from collections import Counter
from ultralytics import YOLO
import csv

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = "yolo11n.pt"

INPUT_VIDEO = "input/test_video.mp4"
OUTPUT_VIDEO = "output/vehicle_counted_video.mp4"

CONFIDENCE = 0.25
TRACKER = "bytetrack.yaml"

# Position of virtual counting line
LINE_POSITION = 0.75

VEHICLE_CLASSES = {
    "car",
    "bus",
    "truck",
    "motorcycle"
}

# ==========================================
# INITIALIZATION
# ==========================================

print("\n==========================================")
print("       YOLO INTELLIGENT VEHICLE COUNTING")
print("==========================================\n")

print("[INFO] Loading YOLO11n...")

model = YOLO(MODEL_PATH)

print("[INFO] Model loaded successfully!")
print("[INFO] Tracker: ByteTrack")

# ==========================================
# OPEN VIDEO
# ==========================================

cap = cv2.VideoCapture(INPUT_VIDEO)

if not cap.isOpened():
    raise RuntimeError("Cannot open input video!")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if fps <= 0:
    fps = 30.0

line_y = int(height * LINE_POSITION)

print(f"[INFO] Resolution: {width}x{height}")
print(f"[INFO] FPS: {fps:.2f}")
print(f"[INFO] Total frames: {total_frames}")
print(f"[INFO] Counting line Y: {line_y}")

# ==========================================
# VIDEO WRITER
# ==========================================

Path("output").mkdir(exist_ok=True)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Cannot create output video!")

# ==========================================
# TRACKING DATA
# ==========================================

previous_positions = {}

counted_ids = set()

vehicle_counts = Counter()

direction_counts = Counter()
crossing_events = []

frame_count = 0
total_crossings = 0

start_time = time.time()

print("\n[INFO] Starting vehicle counting...\n")

# ==========================================
# MAIN PROCESSING LOOP
# ==========================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        results = model.track(
            frame,
            persist=True,
            tracker=TRACKER,
            conf=CONFIDENCE,
            verbose=False
        )

        result = results[0]

        annotated_frame = result.plot()

        # Draw virtual counting line
        cv2.line(
            annotated_frame,
            (0, line_y),
            (width, line_y),
            (0, 255, 255),
            4
        )

        # Extract tracking information
        if (
            result.boxes is not None
            and result.boxes.id is not None
        ):

            boxes = result.boxes

            track_ids = boxes.id.int().cpu().tolist()
            class_ids = boxes.cls.int().cpu().tolist()
            coordinates = boxes.xyxy.cpu().tolist()

            for track_id, class_id, box in zip(
                track_ids,
                class_ids,
                coordinates
            ):

                class_name = model.names[class_id]

                # Ignore non-vehicle objects
                if class_name not in VEHICLE_CLASSES:
                    continue

                x1, y1, x2, y2 = box

                # Calculate object center
                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)

                # Draw center point
                cv2.circle(
                    annotated_frame,
                    (center_x, center_y),
                    5,
                    (0, 255, 0),
                    -1
                )

                # Check previous position
                if track_id in previous_positions:

                    previous_y = previous_positions[track_id]

                    direction = None

                    # Moving downward
                    if previous_y < line_y <= center_y:
                        direction = "DOWN"

                    # Moving upward
                    elif previous_y > line_y >= center_y:
                        direction = "UP"

                    # Count only once per tracking ID
                    if (
                        direction is not None
                        and track_id not in counted_ids
                    ):

                        counted_ids.add(track_id)

                        vehicle_counts[class_name] += 1

                        direction_counts[direction] += 1

                        total_crossings += 1

                        crossing_events.append({
                         "track_id": track_id,
                         "class": class_name,
                         "direction": direction,
                         "frame": frame_count + 1,
                         "time_seconds": round((frame_count + 1) / fps, 2)
                        })

                        print(
                          f"[COUNT] ID {track_id} | "
                          f"{class_name} | {direction}"
                        )

                # Update object position
                previous_positions[track_id] = center_y

        # ==================================
        # DISPLAY COUNTING STATISTICS
        # ==================================

        cv2.rectangle(
            annotated_frame,
            (20, 20),
            (470, 260),
            (30, 30, 30),
            -1
        )

        cv2.putText(
            annotated_frame,
            "VEHICLE COUNTING SYSTEM",
            (35, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Total vehicles: {total_crossings}",
            (35, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Cars: {vehicle_counts['car']}",
            (35, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Buses: {vehicle_counts['bus']}",
            (35, 175),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Trucks: {vehicle_counts['truck']}",
            (250, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Motorcycles: {vehicle_counts['motorcycle']}",
            (250, 175),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        cv2.putText(
            annotated_frame,
            f"UP: {direction_counts['UP']} | DOWN: {direction_counts['DOWN']}",
            (35, 225),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        # Save frame
        writer.write(annotated_frame)

        frame_count += 1

        if frame_count % 30 == 0:

            progress = frame_count / total_frames * 100

            print(
                f"\r[PROCESSING] {progress:.1f}% "
                f"({frame_count}/{total_frames})",
                end=""
            )

finally:

    cap.release()
    writer.release()

# ==========================================
# FINAL REPORT
# ==========================================

elapsed_time = time.time() - start_time

# ==========================================
# CSV REPORT GENERATION
# ==========================================

Path("reports").mkdir(exist_ok=True)

processing_fps = (
    frame_count / elapsed_time
    if elapsed_time > 0 else 0
)

# ------------------------------------------
# 1. VEHICLE CROSSINGS REPORT
# ------------------------------------------

crossings_file = "reports/vehicle_crossings.csv"

with open(
    crossings_file,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    fieldnames = [
        "track_id",
        "class",
        "direction",
        "frame",
        "time_seconds"
    ]

    csv_writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    csv_writer.writeheader()
    csv_writer.writerows(crossing_events)

# ------------------------------------------
# 2. VEHICLE SUMMARY REPORT
# ------------------------------------------

summary_file = "reports/vehicle_summary.csv"

summary_data = [
    {"metric": "Total vehicles", "value": total_crossings},
    {"metric": "Cars", "value": vehicle_counts["car"]},
    {"metric": "Buses", "value": vehicle_counts["bus"]},
    {"metric": "Trucks", "value": vehicle_counts["truck"]},
    {"metric": "Motorcycles", "value": vehicle_counts["motorcycle"]},
    {"metric": "UP direction", "value": direction_counts["UP"]},
    {"metric": "DOWN direction", "value": direction_counts["DOWN"]},
    {"metric": "Processed frames", "value": frame_count},
    {"metric": "Processing time (seconds)", "value": round(elapsed_time, 2)},
    {"metric": "Processing FPS", "value": round(processing_fps, 2)}
]

with open(
    summary_file,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    csv_writer = csv.DictWriter(
        file,
        fieldnames=["metric", "value"]
    )

    csv_writer.writeheader()
    csv_writer.writerows(summary_data)

print("\n[INFO] CSV reports generated successfully!")
print(f"[INFO] Crossings report: {crossings_file}")
print(f"[INFO] Summary report: {summary_file}")


print("\n\n==========================================")
print("          VEHICLE COUNTING RESULTS")
print("==========================================")

print(f"Processed frames: {frame_count}")

print(f"Total vehicles counted: {total_crossings}")

print("\nVehicles by class:")

for name in sorted(VEHICLE_CLASSES):
    print(f"  {name}: {vehicle_counts[name]}")

print("\nVehicles by direction:")

print(f"  UP: {direction_counts['UP']}")
print(f"  DOWN: {direction_counts['DOWN']}")

print(f"\nProcessing time: {elapsed_time:.2f} seconds")

print(f"Output video: {OUTPUT_VIDEO}")

print("\n[INFO] Vehicle counting completed!")
print("==========================================\n")
