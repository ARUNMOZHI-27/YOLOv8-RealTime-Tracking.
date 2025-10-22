from ultralytics import YOLO
import cv2
import torch
import time

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running on {device.upper()}")

model = YOLO("yolov8n.pt")  # YOLOv8 model

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Cannot open webcam")
    exit()

frame_count = 0
unique_counts = {}  # store unique IDs per class
prev_time = time.time()

print("✅ Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_count += 1

    # Run YOLO detection with tracking
    results = model.track(frame, device=device, tracker="bytetrack.yaml", verbose=False)  # tracker enabled

    annotated_frame = results[0].plot()

    frame_counts = {}
    # Process tracked objects
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = model.names[cls_id]
        track_id = int(box.id[0])  # unique tracker ID

        # Update unique counts
        if label not in unique_counts:
            unique_counts[label] = set()
        unique_counts[label].add(track_id)

        # Frame counts
        frame_counts[label] = frame_counts.get(label, 0) + 1

    # Print frame detections
    if frame_counts:
        print(f"\n--- Frame {frame_count} detections ---")
        for label, count in frame_counts.items():
            print(f"{label}: {count} (unique so far: {len(unique_counts[label])})")
    else:
        print(f"\n--- Frame {frame_count} detections ---")
        print("No objects detected")

    # Display
    cv2.imshow("YOLOv8 Tracking", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("✅ Detection ended safely.")
