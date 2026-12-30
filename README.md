# Real-Time Bag Counting

Counts bags moving through a truck loading bay from a live camera feed, and links each count to the truck being loaded using its RFID tag.

**Stack:** Python, YOLOv8 (Ultralytics), OpenCV, MQTT, FastAPI

## How it works

```mermaid
flowchart LR
    CAM[Camera or video file] --> YOLO[YOLOv8 detection + tracking]
    YOLO --> ROI[Zone counter]
    RFID[RFID reader] -->|MQTT| TRUCK[Truck state]
    TRUCK --> ROI
    ROI -->|MQTT| LIVE[Live count]
    ROI -->|HTTP| API[Backend: loading start / end]
    YOLO --> FEED[Annotated feed at /video]
```

1. An RFID read opens a loading session. The first tag is the truck's primary tag. Other tags seen within 3 minutes are stored as secondary tags.
2. YOLO detects and tracks objects, giving each one an ID that persists across frames.
3. When the centre of a tracked bag enters the counting zone for the first time, the count goes up by one. The ID is remembered, so a bag that stays in the zone isn't counted twice.
4. Each new count is published over MQTT. When the truck leaves or loading goes idle, the final count and a snapshot go to the backend.

## Run it

Needs Python 3.9+ and an MQTT broker such as Mosquitto.

```bash
git clone https://github.com/The-Dataguy008/AI-Bag-Counting.git
cd AI-Bag-Counting
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # set VIDEO_PATH and the counting zone
python main.py
```

Counting starts after the first RFID read. To simulate one:

```bash
mosquitto_pub -t bagcounting -m '{"data": {"idHex": "TAG1"}}'
```

The trained bag-detection weights are not included. The example config uses stock YOLOv8n, which knows classes such as `suitcase` and `backpack`. For other bags, train your own model and set `MODEL_PATH` and `TARGET_CLASS_NAME`.

## Interfaces

| Interface | Direction | Purpose |
|---|---|---|
| MQTT `<base_topic>` | in | RFID reads |
| MQTT `<base_topic>/<client_prefix>/status` | out | Live count |
| `POST /api/bagcountingstart`, `/api/bagcountingend` on `BAG_API_BASE_URL` | out | Session start and final count |
| `GET :8081/video` | serves | Annotated live feed |
| `GET :8081/health` | serves | Health check |
| `POST :8081/reset_counts` | serves | Reset all counts |

Example count message:

```json
{"timestamp": 1700000000, "tag_id": "TAG1", "other_tags": [], "bag_count": 2}
```

The HTTP endpoints have no authentication. Keep them on a private network.

## Code layout

| Path | Contents |
|---|---|
| `main.py` | Detection, tracking, counting, truck sessions, HTTP endpoints |
| `mqtt_handler.py` | MQTT connection, publish and subscribe |
| `logger_setup.py` | JSON logging to console, file or Logstash |
| `two_service/` | Alternative design: `bay_checker.py` tracks bay occupancy, `baggage_counter.py` counts using centroid matching |

## Limitations

- If the tracker loses a bag and gives it a new ID inside the zone, that bag is counted twice.
- The counting zone is a fixed rectangle, so it must be set again if the camera moves.
- State is held in memory. Restarting mid-load loses the current count.
