import cv2
from ultralytics import YOLO
import time

# Load models
ambulance_model = YOLO("runs/detect/train4/weights/best.pt")  # custom ambulance model
vehicle_model = YOLO("yolov8n.pt")  # pretrained YOLOv8n for other vehicles

# Open webcam
cap = cv2.VideoCapture(0)

# Track signals
current_green = "Lane A"
last_switch_time = time.time()
last_print_time = time.time()

# Timings
SWITCH_DELAY = 4    # seconds before switching lanes
PRINT_DELAY = 4     # seconds before printing
AMBULANCE_HOLD = 6  # keep ambulance active for N seconds

# Ambulance detection memory
last_ambulance_lane = None
last_ambulance_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1280, 720))

    # Run detection
    ambulance_results = ambulance_model(frame, imgsz=640, verbose=False)[0]
    vehicle_results = vehicle_model(frame, imgsz=640, verbose=False)[0]

    lane_a, lane_b = 0, 0
    ambulance_lane = None

    # ✅ Ambulance detection
    for box in ambulance_results.boxes:
        cls = int(box.cls[0])
        label = ambulance_model.names[cls]  # should be "ambulance"

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cx = (x1 + x2) // 2

        if cx < frame.shape[1] // 2:
            lane_a += 1
            ambulance_lane = "Lane A"
        else:
            lane_b += 1
            ambulance_lane = "Lane B"

        # Draw ambulance boxes
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(frame, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # ✅ Other vehicles detection
    for box in vehicle_results.boxes:
        cls = int(box.cls[0])
        label = vehicle_model.names[cls]

        # Skip ambulance (we already detected with custom model)
        if label == "ambulance":
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cx = (x1 + x2) // 2

        if cx < frame.shape[1] // 2:
            lane_a += 1
        else:
            lane_b += 1

        # Draw vehicle boxes
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # 🚨 Ambulance priority logic
    current_time = time.time()
    if ambulance_lane:
        last_ambulance_lane = ambulance_lane
        last_ambulance_time = current_time

    if last_ambulance_lane and (current_time - last_ambulance_time < AMBULANCE_HOLD):
        if current_green != last_ambulance_lane:
            current_green = last_ambulance_lane
            print(f"🚨 Emergency! Ambulance detected in {last_ambulance_lane} → Switching GREEN")
        cv2.putText(frame, f"🚨 Ambulance Priority: {last_ambulance_lane} GREEN",
                    (400, 680), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
    else:
        # Normal traffic switching
        if current_time - last_switch_time > SWITCH_DELAY:
            if lane_a > lane_b and current_green != "Lane A":
                current_green = "Lane A"
                last_switch_time = current_time
            elif lane_b > lane_a and current_green != "Lane B":
                current_green = "Lane B"
                last_switch_time = current_time

    # Draw lane divider
    cv2.line(frame, (frame.shape[1] // 2, 0),
             (frame.shape[1] // 2, frame.shape[0]), (0, 255, 255), 3)

    # Lane labels + signals
    cv2.putText(frame, f"Lane A: {lane_a} | {'GREEN' if current_green == 'Lane A' else 'RED'}",
                (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 0) if current_green == "Lane A" else (0, 0, 255), 2)

    cv2.putText(frame, f"Lane B: {lane_b} | {'GREEN' if current_green == 'Lane B' else 'RED'}",
                (frame.shape[1] // 2 + 50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 0) if current_green == "Lane B" else (0, 0, 255), 2)

    # Print status every PRINT_DELAY seconds
    if current_time - last_print_time >= PRINT_DELAY:
        print(f"Traffic Status | Lane A: {lane_a} cars | Lane B: {lane_b} cars | Current Green: {current_green}")
        last_print_time = current_time

    # Show video
    cv2.imshow("Smart Traffic Light", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
