
import cv2
import time
from pathlib import Path
from ultralytics import YOLO
from collections import Counter

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = "yolo11n.pt"

INPUT_VIDEO = "input/test_video.mp4"
OUTPUT_VIDEO = "output/tracked_video.mp4"

CONFIDENCE = 0.25
TRACKER = "bytetrack.yaml"

# ==========================================
# INITIALIZATION
# ==========================================

print("\n==========================================")
print("       YOLO OBJECT DETECTION & TRACKING")
print("==========================================\n")

print("[INFO] Loading YOLO11n model...")

model = YOLO(MODEL_PATH)

print("[INFO] Model loaded successfully!")
print(f"[INFO] Tracking algorithm: ByteTrack")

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

print(f"[INFO] Resolution: {width}x{height}")
print(f"[INFO] Original FPS: {fps:.2f}")
print(f"[INFO] Total frames: {total_frames}")

# ==========================================
# OUTPUT VIDEO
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
# TRACKING STATISTICS
# ==========================================

frame_count = 0

total_tracked_detections = 0

unique_track_ids = set()

track_classes = {}

class_counts = Counter()

start_time = time.time()

print("\n[INFO] Starting object tracking...\n")

# ==========================================
# MAIN TRACKING LOOP
# ==========================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # YOLO + ByteTrack
        results = model.track(
            frame,
            persist=True,
            tracker=TRACKER,
            conf=CONFIDENCE,
            verbose=False
        )

        result = results[0]

        # Draw bounding boxes and tracking IDs
        annotated_frame = result.plot()

        # Extract tracking information
        if result.boxes is not None and result.boxes.id is not None:

            boxes = result.boxes
            track_ids = boxes.id.int().cpu().tolist()
            class_ids = boxes.cls.int().cpu().tolist()

            for track_id, class_id in zip(track_ids, class_ids):

                class_name = model.names[class_id]

                unique_track_ids.add(track_id)

                track_classes[track_id] = class_name

                total_tracked_detections += 1

        # Save annotated frame
        writer.write(annotated_frame)

        frame_count += 1

        # Progress monitoring
        if frame_count % 30 == 0:

            progress = (frame_count / total_frames) * 100

            print(
                f"\r[TRACKING] {progress:.1f}% "
                f"({frame_count}/{total_frames} frames)",
                end=""
            )

finally:

    cap.release()
    writer.release()

# ==========================================
# FINAL STATISTICS
# ==========================================

elapsed_time = time.time() - start_time

# Count unique tracked objects by class
class_counts = Counter(track_classes.values())

processing_fps = (
    frame_count / elapsed_time
    if elapsed_time > 0 else 0
)

print("\n\n==========================================")
print("           TRACKING RESULTS")
print("==========================================")

print(f"Processed frames: {frame_count}")

print(f"Tracked detections: {total_tracked_detections}")

print(f"Unique tracked objects: {len(unique_track_ids)}")

print(f"Processing time: {elapsed_time:.2f} seconds")

print(f"Processing FPS: {processing_fps:.2f}")

print("\nUnique tracked objects by class:")

for class_name, count in class_counts.most_common():

    print(f"  {class_name}: {count}")

print("\nOutput video:", OUTPUT_VIDEO)

print("\n[INFO] Tracking completed successfully!")

print("==========================================\n")
