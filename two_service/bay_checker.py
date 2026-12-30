import os
import cv2
import time
import threading
import json
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, JSONResponse
from dotenv import load_dotenv
from ultralytics import YOLO
import paho.mqtt.client as mqtt
import uuid
from fastapi.staticfiles import StaticFiles

# Create temp folder for screenshots
os.makedirs("temp", exist_ok=True)

# Load environment variables
load_dotenv()

# ========================
# Global State
# ========================
state_lock = threading.Lock()
global_primary_tag = None
global_secondary_tags = []
bay_occupied_status = False
last_tag_detection_time = 0
latest_frame = None

TAG_DETECTION_TIMEOUT_SECONDS = 60

# ========================
# Load YOLO Model
# ========================
MODEL_PATH = os.getenv("MODEL_PATH", "models/best.pt")
VIDEO_PATH = os.getenv("VIDEO_PATH", 0)  # RTSP or webcam
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", 0.25))
TARGET_CLASS_NAME = "truck"
ROI_X1 = int(os.getenv("ROI_1_X1", 0))
ROI_Y1 = int(os.getenv("ROI_1_Y1", 0))
ROI_X2 = int(os.getenv("ROI_1_X2", 0))
ROI_Y2 = int(os.getenv("ROI_1_Y2", 0))


model = YOLO(MODEL_PATH)

# ========================
# MQTT Setup
# ========================
mqtt_broker = os.getenv("MQTT_BROKER_ADDRESS", "localhost")
mqtt_port = int(os.getenv("MQTT_BROKER_PORT", "1883"))
mqtt_topic = os.getenv("MQTT_BASE_TOPIC", "bagcounting")
mqtt_client_id_prefix = os.getenv("MQTT_CLIENT_ID_PREFIX", "cam01test")




def on_message(client, userdata, msg):
    global global_primary_tag, global_secondary_tags, bay_occupied_status, last_tag_detection_time

    #if msg.retain:
    #    print(f"[MQTT] Ignoring retained message on topic {msg.topic}")
    #    return

    try:
        payload = json.loads(msg.payload.decode())
        topic = msg.topic
        with state_lock:
            if topic == mqtt_topic:
                # Old logic: parse tag id from rfid messages
                tag_id = payload.get("data", {}).get("idHex")
                if not tag_id:
                    return

                last_tag_detection_time = time.time()
                if global_primary_tag is None:
                    global_primary_tag = tag_id
                    bay_occupied_status = True
                    print(f"[RFID] Truck arrived: {tag_id}")
                elif tag_id != global_primary_tag and tag_id not in global_secondary_tags:
                    global_secondary_tags.append(tag_id)

            elif topic == f"{mqtt_topic}/{mqtt_client_id_prefix}":
                # New logic: parse bag counting status from this topic
                primary_tag = payload.get("primary_tag")
                secondary_tags = payload.get("secondary_tags", [])
                bag_counting_running = payload.get("bag_counting_running", False)

                last_tag_detection_time = time.time()

                if bag_counting_running:
                    bay_occupied_status = True
                    global_primary_tag = primary_tag
                    global_secondary_tags = secondary_tags
                    print(f"[BAGCOUNTING] Active: Primary tag {primary_tag}, Secondary tags {secondary_tags}")
                else:
                    bay_occupied_status = False
                    global_primary_tag = None
                    global_secondary_tags = []
                    print("[BAGCOUNTING] Inactive")

    except Exception as e:
        print(f"[MQTT] Error processing message on topic {msg.topic}: {e}")


def on_connect(client, userdata, flags, reasonCode, properties=None):
    if reasonCode == 0:
        print("✅ Connected to MQTT Broker!")
        client.subscribe(mqtt_topic)
        client.subscribe(f"{mqtt_topic}/{mqtt_client_id_prefix}")
    else:
        print(f"❌ Failed to connect, reason code {reasonCode}")

def mqtt_loop():
    client_id = f"{mqtt_client_id_prefix}_{uuid.uuid4().hex[:8]}"
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)

    client.on_connect = on_connect
    client.on_message = on_message

    client.connect(mqtt_broker, mqtt_port, keepalive=60)

    # Blocking call to process network events and maintain connection
    client.loop_forever()

# ========================
# Bay Occupancy Checker
# ========================
def check_bay_occupancy():
    global global_primary_tag, global_secondary_tags, bay_occupied_status
    while True:
        with state_lock:
            if global_primary_tag:
                if time.time() - last_tag_detection_time > TAG_DETECTION_TIMEOUT_SECONDS:
                    print(f"[EVENT] Truck {global_primary_tag} right bay.")
                    global_primary_tag = None
                    global_secondary_tags = []
                    bay_occupied_status = False
        time.sleep(1)

def is_inside_roi(x_center, y_center):
    return ROI_X1 <= x_center <= ROI_X2 and ROI_Y1 <= y_center <= ROI_Y2
# ========================
# YOLO Video Detection
# ========================
def video_detection_loop():
    global latest_frame, bay_occupied_status
    cap = cv2.VideoCapture(VIDEO_PATH)

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(1)
            continue

        # Draw ROI rectangle
        cv2.rectangle(frame, (ROI_X1, ROI_Y1), (ROI_X2, ROI_Y2), (0, 255, 0), 5)

        truck_in_roi = False
        results = model(frame)

        for r in results:
            for box in r.boxes:
                cls = model.names[int(box.cls[0])]
                conf = float(box.conf[0])

                if cls == TARGET_CLASS_NAME and conf > CONFIDENCE_THRESHOLD:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    x_center = (x1 + x2) // 2
                    y_center = (y1 + y2) // 2

                    # Draw bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # If RFID tag detected, add it above bounding box
                    with state_lock:
                        if global_primary_tag:
                            label_text = f"{cls} {conf:.2f} | Tag: {global_primary_tag}"
                        else:
                            label_text = f"{cls} {conf:.2f}"

                    # Draw label
                    cv2.putText(frame, label_text, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                    # ✅ Only count if inside ROI
                    if is_inside_roi(x_center, y_center):
                        truck_in_roi = True

        with state_lock:
            if truck_in_roi and not bay_occupied_status:
                bay_occupied_status = True
                print(f"[YOLO] Truck entered ROI: {ROI_X1},{ROI_Y1},{ROI_X2},{ROI_Y2}")
            elif not truck_in_roi and bay_occupied_status and global_primary_tag is None:
                bay_occupied_status = False
                print("[YOLO] Bay empty (no truck in ROI).")

        latest_frame = frame


# ========================
# FastAPI Server
# ========================
app = FastAPI()
# Serve temp folder as static files
app.mount("/temp", StaticFiles(directory="temp"), name="temp")

@app.get("/video")
def video_feed():
    def generate_frames():
        while True:
            if latest_frame is not None:
                _, jpeg = cv2.imencode('.jpg', latest_frame)
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
            time.sleep(0.04)
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

last_screenshot_tag = None
last_entry_screenshot_file = None
last_exit_screenshot_file = None
last_exit_tag = None
last_bay_state = False  # Previous bay_occupied_status

@app.get("/status")
def get_status():
    global last_screenshot_tag, last_entry_screenshot_file
    global last_exit_screenshot_file, last_exit_tag, last_bay_state

    with state_lock:
        # If bay occupied but no entry screenshot yet, save one immediately
        if bay_occupied_status and last_entry_screenshot_file is None:
            print(f"[INFO] Bay occupied but no entry screenshot, trying to save now.")
            if latest_frame is not None:
                filename = f"{uuid.uuid4().hex}_entry.jpg"
                filepath = os.path.join("temp", filename)
                os.makedirs("temp", exist_ok=True)
                saved = cv2.imwrite(filepath, latest_frame)
                if saved:
                    last_entry_screenshot_file = f"/temp/{filename}"
                    last_screenshot_tag = global_primary_tag
                    print(f"[INFO] Entry screenshot saved at {filepath}")
                else:
                    print("[WARN] Failed to save entry screenshot")
            else:
                print("[WARN] latest_frame is None, cannot save entry screenshot")

        # Entry event - bay just became occupied
        if bay_occupied_status and not last_bay_state:
            if latest_frame is not None:
                filename = f"{uuid.uuid4().hex}_entry.jpg"
                filepath = os.path.join("temp", filename)
                os.makedirs("temp", exist_ok=True)
                cv2.imwrite(filepath, latest_frame)
                last_screenshot_tag = global_primary_tag
                last_entry_screenshot_file = f"/temp/{filename}"
                print(f"[INFO] New entry event - screenshot saved at {filepath}")

        # Exit event - bay just became free
        elif not bay_occupied_status and last_bay_state:
            if latest_frame is not None:
                filename = f"{uuid.uuid4().hex}_exit.jpg"
                filepath = os.path.join("temp", filename)
                os.makedirs("temp", exist_ok=True)
                cv2.imwrite(filepath, latest_frame)
                last_exit_screenshot_file = f"/temp/{filename}"
                last_exit_tag = last_screenshot_tag
                print(f"[INFO] Exit event - screenshot saved at {filepath}")

            # ✅ Reset all state so next truck is treated as new
            last_entry_screenshot_file = None
            last_screenshot_tag = None
            last_exit_screenshot_file = None
            last_exit_tag = None

        # Update bay state
        last_bay_state = bay_occupied_status

        return JSONResponse({
            "bay_occupied_status": bay_occupied_status,
            "primary_tag": global_primary_tag if bay_occupied_status else None,
            "secondary_tags": global_secondary_tags,
            "entry_screenshot_url": last_entry_screenshot_file,
            "exit_primary_tag": last_exit_tag,
            "exit_screenshot_url": last_exit_screenshot_file
        })





# ========================
# Start background threads
# ========================
if __name__ == "__main__":
    import threading
    import uvicorn

    # Start MQTT client loop in a thread (blocking inside)
    threading.Thread(target=mqtt_loop, daemon=False).start()

    # Start bay occupancy checker in a thread
    threading.Thread(target=check_bay_occupancy, daemon=False).start()

    # Start video detection loop in a thread
    threading.Thread(target=video_detection_loop, daemon=False).start()

    # Run your ASGI app with Uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)
