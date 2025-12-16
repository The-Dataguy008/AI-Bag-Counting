import os
import uuid
import cv2
import time
import threading
from dotenv import load_dotenv
from ultralytics import YOLO
import requests
import io
import tempfile
from urllib.parse import urljoin
from PIL import Image
import numpy as np
from flask import Flask, Response
import math
import json
import paho.mqtt.client as mqtt

# ------------------ Load Config ------------------
load_dotenv()

MODEL_PATH = os.getenv("MODEL_PATH")
VIDEO_PATH = os.getenv("VIDEO_PATH")
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", 0.35))
TARGET_CLASS_NAME = os.getenv("TARGET_CLASS_NAME", "Baggage")

MQTT_BROKER = os.getenv("MQTT_BROKER_ADDRESS", "localhost")
MQTT_PORT = int(os.getenv("MQTT_BROKER_PORT", 1883))
MQTT_CLIENT_ID_PREFIX = os.getenv("MQTT_CLIENT_ID_PREFIX", "cam01test")
MQTT_BASE_TOPIC = os.getenv("MQTT_BASE_TOPIC", "bagcounting")
MQTT_EVENT_TOPIC = f"{MQTT_BASE_TOPIC}/{MQTT_CLIENT_ID_PREFIX}/status"

ROI_X1 = int(os.getenv("ROI_1_X1", 100))
ROI_Y1 = int(os.getenv("ROI_1_Y1", 100))
ROI_X2 = int(os.getenv("ROI_1_X2", 500))
ROI_Y2 = int(os.getenv("ROI_1_Y2", 500))

BAY_CHECKER_STATUS_URL = os.getenv("BAY_CHECKER_STATUS_URL", "http://localhost:5000/status")

FRAME_SKIP = 3  # Process every 3rd frame for speedup
RESIZE_WIDTH = int(os.getenv("RESIZE_WIDTH", 640))
RESIZE_HEIGHT = int(os.getenv("RESIZE_HEIGHT", 360))

IDLE_TIMEOUT = 300  # seconds

# ------------------ Globals ------------------
counting_active = False
primary_tag = None
secondary_tags = []
frame_to_stream = None  # last processed frame
baggage_count = 0
counting_running = False  # Shared flag for counting state

frame_lock = threading.Lock()

# Flask app
app = Flask(__name__)

mqtt_client = None

def init_mqtt():
    global mqtt_client
    try:
        client_id = f"{MQTT_CLIENT_ID_PREFIX}_{uuid.uuid4().hex[:8]}"
        mqtt_client = mqtt.Client(client_id=client_id)

        MQTT_USERNAME = os.getenv("MQTT_USERNAME", None)
        MQTT_PASSWORD = os.getenv("MQTT_PASSWORD", None)
        if MQTT_USERNAME and MQTT_PASSWORD:
            mqtt_client.username_pw_set(MQTT_USERNAME, MQTT_PASSWORD)

        def on_connect(client, userdata, flags, rc):
            if rc == 0:
                print(f"🔌 Connected to MQTT broker at {MQTT_BROKER}:{MQTT_PORT} with client ID {client_id}")
            else:
                print(f"❌ MQTT connection failed with return code {rc}")

        def on_disconnect(client, userdata, rc):
            print(f"⚠️ MQTT disconnected with return code {rc}")

        mqtt_client.on_connect = on_connect
        mqtt_client.on_disconnect = on_disconnect

        mqtt_client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
        mqtt_client.loop_start()
        return True
    except Exception as e:
        print(f"❌ Exception during MQTT connect: {e}")
        return False

def is_inside_roi(x_center, y_center):
    return ROI_X1 <= x_center <= ROI_X2 and ROI_Y1 <= y_center <= ROI_Y2

def fetch_bay_status():
    global counting_active, primary_tag, secondary_tags, baggage_count, counting_running
    prev_primary_tag = None
    base_url = BAY_CHECKER_STATUS_URL.rsplit("/", 1)[0]

    while True:
        try:
            if not counting_running:  # Only fetch status if not counting
                r = requests.get(BAY_CHECKER_STATUS_URL, timeout=2)
                data = r.json()

                new_primary_tag = data.get("primary_tag")
                new_secondary_tags = data.get("secondary_tags", [])

                # Update global secondary_tags thread-safely
                with frame_lock:
                    secondary_tags.clear()
                    secondary_tags.extend(new_secondary_tags)

                counting_active = bool(new_primary_tag)
                entry_screenshot_url = data.get("entry_screenshot_url")
                exit_screenshot_url = data.get("exit_screenshot_url")

                # START counting condition
                if prev_primary_tag is None and new_primary_tag:
                    print(f"🟢 Counting START for tag {new_primary_tag}")
                    primary_tag = new_primary_tag
                    with frame_lock:
                        baggage_count = 0  # Reset count

                    image = fetch_image_from_url(urljoin(base_url, entry_screenshot_url)) if entry_screenshot_url else None

                    call_bagcounting_start_api(
                        tag_id=new_primary_tag,
                        count=0,
                        other_tags=secondary_tags,
                        image=image
                    )

                # END counting condition
                elif prev_primary_tag and new_primary_tag is None:
                    print(f"🔴 Counting END for tag {prev_primary_tag}")

                    image = fetch_image_from_url(urljoin(base_url, exit_screenshot_url)) if exit_screenshot_url else None

                    call_bagcounting_end_api(
                        tag_id=prev_primary_tag,
                        count=baggage_count,
                        other_tags=secondary_tags,
                        image=image
                    )
                    primary_tag = None
                    with frame_lock:
                        baggage_count = 0

                prev_primary_tag = new_primary_tag
            else:
                # If counting is running, skip fetching
                time.sleep(1)
                continue

        except Exception as e:
            print(f"[BayChecker] Error fetching status: {e}")

        time.sleep(1)

def fetch_image_from_url(url):
    try:
        print(f"📥 Fetching image from {url}")
        resp = requests.get(url, timeout=5)
        resp.raise_for_status()

        image_bytes = io.BytesIO(resp.content)
        pil_img = Image.open(image_bytes).convert("RGB")
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception as e:
        print(f"❌ Failed to fetch image: {e}")
        return None

def call_bagcounting_start_api(tag_id, count, other_tags, image=None):
    url = "http://localhost:8000/api/bagcountingstart"
    payload = {
        "tag": tag_id,
        "count": count,
        "other_tags": other_tags if isinstance(other_tags, list) else []
    }
    send_image_payload(url, payload, image)

def call_bagcounting_end_api(tag_id, count, other_tags, image=None):
    url = "http://localhost:8000/api/bagcountingend"
    payload = {
        "tag": tag_id,
        "count": count,
        "other_tags": other_tags if isinstance(other_tags, list) else []
    }
    send_image_payload(url, payload, image)

def send_image_payload(url, payload, image):
    files = {}
    temp_file_path = None
    try:
        if image is not None and isinstance(image, np.ndarray):
            temp_file = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
            temp_file_path = temp_file.name
            try:
                success = cv2.imwrite(temp_file_path, image)
                if not success:
                    raise IOError("cv2.imwrite failed.")
                temp_file.flush()
                os.fsync(temp_file.fileno())
            finally:
                temp_file.close()

            files['image'] = ('image.jpg', open(temp_file_path, 'rb'), 'image/jpeg')
            print(f"📸 Temp image saved at: {temp_file_path}")
        else:
            print("⚠️ No valid image provided.")

        if files:
            response = requests.post(url, data=payload, files=files)
        else:
            response = requests.post(url, json=payload)

        response.raise_for_status()
        print("✅ API Response:", response.json())

    except requests.exceptions.RequestException as e:
        print("❌ API call error:", e)

    finally:
        if 'image' in files:
            files['image'][1].close()
        if temp_file_path and os.path.exists(temp_file_path):
            os.remove(temp_file_path)
            print(f"🧹 Temp file deleted: {temp_file_path}")

def publish_count_update(tag_id, secondary_tags, count, isrunning):
    global mqtt_client
    payload = {
        "tag_id": tag_id,
        "other_tags": secondary_tags,
        "bag_count": count,
        "timestamp": int(time.time()),
        "bag_counting_running": isrunning
    }
    try:
        if mqtt_client is not None:
            mqtt_client.publish(MQTT_EVENT_TOPIC, json.dumps(payload), qos=1)
            print(f"📡 Published to MQTT topic '{MQTT_EVENT_TOPIC}': {payload}")
        else:
            print("⚠️ MQTT client not initialized, skipping publish")
    except Exception as e:
        print(f"❌ MQTT publish error: {e}")

def euclidean_dist(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

class VideoProcessor:
    def __init__(self, model, video_path):
        self.cap = cv2.VideoCapture(video_path)
        self.model = model
        self.lock = threading.Lock()
        self.frame = None  # latest raw frame
        self.annotated_frame = None  # latest annotated frame
        self.stopped = False

        self.baggage_count = 0
        self.counting_started = False
        self.last_detection_time = None
        self.previous_inside_ids = set()

    def read_frames(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.5)
                continue
            with self.lock:
                self.frame = frame.copy()
            time.sleep(0.01)

    def detect_and_count(self):
        global frame_to_stream, counting_active, primary_tag, secondary_tags, baggage_count, counting_running

        frame_idx = 0
        previous_centroids = []
        previous_centroids_outside_roi = []

        while not self.stopped:
            with self.lock:
                frame = self.frame.copy() if self.frame is not None else None

            if frame is None:
                time.sleep(0.05)
                continue

            frame_idx += 1
            if frame_idx % FRAME_SKIP != 0:
                with self.lock:
                    if self.annotated_frame is not None:
                        frame_to_stream = self.annotated_frame.copy()
                time.sleep(0.01)
                continue

            # Resize for faster detection
            if RESIZE_WIDTH and RESIZE_HEIGHT:
                small_frame = cv2.resize(frame, (RESIZE_WIDTH, RESIZE_HEIGHT))
            else:
                small_frame = frame

            scale_x = frame.shape[1] / small_frame.shape[1]
            scale_y = frame.shape[0] / small_frame.shape[0]

            results = self.model.predict(source=small_frame, conf=CONFIDENCE_THRESHOLD, show=False)

            annotated = frame.copy()
            current_centroids = []

            for r in results:
                boxes = r.boxes
                for box in boxes:
                    cls_id = int(box.cls.cpu().numpy()) if hasattr(box.cls, "cpu") else int(box.cls)
                    conf = float(box.conf.cpu().numpy()) if hasattr(box.conf, "cpu") else float(box.conf)
                    cls_name = self.model.names[cls_id]

                    # Uncomment for verbose debug:
                    # print(f"Detected class: {cls_name} with confidence {conf:.2f}")

                    if cls_name == TARGET_CLASS_NAME and conf >= CONFIDENCE_THRESHOLD:
                        coords = box.xyxy[0]
                        if hasattr(coords, "cpu"):
                            coords = coords.cpu().numpy()
                        x1, y1, x2, y2 = coords

                        # Scale coordinates to original frame
                        x1 = int(x1 * scale_x)
                        y1 = int(y1 * scale_y)
                        x2 = int(x2 * scale_x)
                        y2 = int(y2 * scale_y)

                        x_center = (x1 + x2) // 2
                        y_center = (y1 + y2) // 2

                        current_centroids.append((x_center, y_center))

                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(annotated, f"{cls_name} {conf:.2f}",
                                    (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6, (0, 255, 0), 2)

            # Check for bags crossing INTO ROI
            new_entries = []
            for c in current_centroids:
                inside_now = is_inside_roi(c[0], c[1])

                # Find closest previous centroid to this one
                closest_prev = None
                min_dist = float('inf')
                for pc in previous_centroids + previous_centroids_outside_roi:
                    dist = euclidean_dist(c, pc)
                    if dist < min_dist:
                        min_dist = dist
                        closest_prev = pc

                # If no close previous centroid, treat as new
                if min_dist > 50:  # 50 px threshold for matching centroid
                    if inside_now and counting_active:
                        new_entries.append(c)
                else:
                    # If previously outside ROI but now inside, count as new entry
                    was_inside_before = closest_prev in previous_centroids
                    if not was_inside_before and inside_now and counting_active:
                        new_entries.append(c)

            if new_entries:
                self.baggage_count += len(new_entries)
                self.last_detection_time = time.time()
                if not self.counting_started:
                    print("▶️ First bag detected — counting started.")
                    self.counting_started = True
                    counting_running = True
                print(f"➕ Counted {len(new_entries)} new bag(s). Total: {self.baggage_count}")
                # Publish count update via MQTT


            # Update previous centroids separated by ROI state
            previous_centroids = [c for c in current_centroids if is_inside_roi(c[0], c[1])]
            previous_centroids_outside_roi = [c for c in current_centroids if not is_inside_roi(c[0], c[1])]

            # Stop counting after idle timeout
            if self.counting_started and self.last_detection_time:
                if time.time() - self.last_detection_time > IDLE_TIMEOUT:
                    with frame_lock:
                        baggage_count = self.baggage_count

                    print("⏹ No activity for 1 min — counting stopped.")
                    self.counting_started = False
                    self.baggage_count = 0
                    previous_centroids = []
                    previous_centroids_outside_roi = []
                    counting_running = False


            # Draw overlay text
            overlay_text = []
            if primary_tag:
                overlay_text.append(f"Primary Tag: {primary_tag}")
                overlay_text.append(f"Secondary Tags: {', '.join(secondary_tags) if secondary_tags else 'None'}")
                overlay_text.append(f"Baggage Count: {self.baggage_count}")
                publish_count_update(primary_tag, secondary_tags, self.baggage_count, True)
            else:
                overlay_text.append("Waiting for Tag ID...")
                publish_count_update(primary_tag, secondary_tags, baggage_count, False)

            cv2.rectangle(annotated, (ROI_X1, ROI_Y1), (ROI_X2, ROI_Y2), (0, 255, 0), 5)
            y_offset = 30
            for line in overlay_text:
                cv2.putText(annotated, line, (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                y_offset += 30

            with self.lock:
                self.annotated_frame = annotated.copy()
            with frame_lock:
                frame_to_stream = annotated.copy()

            time.sleep(0.01)

    def stop(self):
        self.stopped = True
        self.cap.release()

def generate_video():
    global frame_to_stream
    while True:
        if frame_to_stream is None:
            time.sleep(0.05)
            continue
        _, buffer = cv2.imencode('.jpg', frame_to_stream)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route("/video")
def video_feed():
    return Response(generate_video(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

if __name__ == "__main__":
    model = YOLO(MODEL_PATH)
    if init_mqtt():
        print("MQTT connected, safe to publish")
    else:
        print("MQTT failed to connect")

    vp = VideoProcessor(model, VIDEO_PATH)

    threading.Thread(target=fetch_bay_status, daemon=False).start()
    threading.Thread(target=vp.read_frames, daemon=False).start()
    threading.Thread(target=vp.detect_and_count, daemon=False).start()

    app.run(host="0.0.0.0", port=5001, debug=False, threaded=True)
