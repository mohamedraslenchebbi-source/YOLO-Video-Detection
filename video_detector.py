
import cv2
import time
from pathlib import Path
from ultralytics import YOLO
from collections import Counter

# =====================================
# CONFIGURATION
# =====================================

MODEL_PATH = "yolo11n.pt"
INPUT_VIDEO = "input/test_video.mp4"
OUTPUT_VIDEO = "output/detected_video.mp4"

CONFIDENCE = 0.25

# =====================================
# LOAD YOLO MODEL
# =====================================

print("\n===================================")
print("       YOLO VIDEO DETECTION")
print("===================================\n")

print("[INFO] Loading YOLO11n model...")

model = YOLO(MODEL_PATH)

print("[INFO] Model loaded successfully!")

# =====================================
# OPEN INPUT VIDEO
# =====================================

cap = cv2.VideoCapture(INPUT_VIDEO)

if not cap.isOpened():
    raise RuntimeError("Cannot open input video!")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if fps <= 0:
    fps = 30.0

print(f"[INFO] Video resolution: {width}x{height}")
print(f"[INFO] FPS: {fps:.2f}")
print(f"[INFO] Total frames: {total_frames}")

# =====================================
# VIDEO WRITER
# =====================================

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

# =====================================
# DETECTION PROCESS
# =====================================

class_counts = Counter()
frame_count = 0
total_detections = 0

start_time = time.time()

print("\n[INFO] Starting video detection...\n")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # YOLO inference
    results = model.predict(
        frame,
        conf=CONFIDENCE,
        verbose=False
    )

    result = results[0]

    # Draw bounding boxes
    annotated_frame = result.plot()

    # Count detected objects
    if result.boxes is not None:

        for box in result.boxes:

            class_id = int(box.cls[0])
            class_name = model.names[class_id]

            class_counts[class_name] += 1
            total_detections += 1

    # Save annotated frame
    writer.write(annotated_frame)

    frame_count += 1

    # Display progress
    if frame_count % 30 == 0:
        progress = (frame_count / total_frames) * 100
        print(
            f"\r[PROCESSING] {progress:.1f}% "
            f"({frame_count}/{total_frames} frames)",
            end=""
        )

# =====================================
# RELEASE RESOURCES
# =====================================

cap.release()
writer.release()

elapsed_time = time.time() - start_time

# =====================================
# FINAL STATISTICS
# =====================================

print("\n\n===================================")
print("         DETECTION RESULTS")
print("===================================")

print(f"Processed frames: {frame_count}")
print(f"Total detections: {total_detections}")
print(f"Processing time: {elapsed_time:.2f} seconds")

print("\nObjects detected by class:")

for class_name, count in class_counts.most_common():
    print(f"  {class_name}: {count}")

print("\nOutput video:", OUTPUT_VIDEO)

print("\n[INFO] Detection completed successfully!")
print("===================================\n")
