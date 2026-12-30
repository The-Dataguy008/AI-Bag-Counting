# mqtt_handler.py

import os
import time
import uuid
import paho.mqtt.client as mqtt
from dotenv import load_dotenv

load_dotenv()

class MQTTHandler:
    def __init__(self, broker_address, broker_port,
                 username=None, password=None,
                 client_id_prefix="edge_device", keepalive=60):

        self.broker_address = broker_address
        self.broker_port = int(broker_port)
        self.username = username
        self.password = password
        self.keepalive = int(keepalive)
        self.is_connected_flag = False
        self.rfid_callback = None

        # Unique client ID
        device_id = str(uuid.uuid4()).split('-')[0]
        self.client_id = f"{client_id_prefix}_{device_id}"

        # Create MQTT client
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=self.client_id)

        # Auth
        if self.username:
            self.client.username_pw_set(self.username, self.password)
        elif self.password:
            print("[MQTT WARNING] Password provided without username")

        # MQTT Callbacks
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_publish = self._on_publish
        self.client.on_message = self._on_message

    def _on_connect(self, client, userdata, flags, rc, properties=None):
        if rc == 0:
            self.is_connected_flag = True
            print(f"[MQTT CONNECTED] ✅ Client ID: {self.client_id}")
        else:
            reasons = {
                1: "Incorrect protocol version",
                2: "Invalid client ID",
                3: "Server unavailable",
                4: "Bad username or password",
                5: "Not authorized"
            }
            print(f"[MQTT ERROR] ❌ Connection failed: {reasons.get(rc, 'Unknown reason')} (Code: {rc})")
            self.is_connected_flag = False

    def _on_disconnect(self, client, userdata, flags, rc, properties=None):
        print(f"[MQTT DISCONNECTED] 🔌 Client ID: {self.client_id} (RC: {rc})")
        self.is_connected_flag = False

    def _on_publish(self, client, userdata, mid, rc=None, properties=None):
        print(f"[MQTT PUBLISHED] ✅ MID: {mid} RC: {rc}")

    def _on_message(self, client, userdata, msg):
        try:
            payload = msg.payload.decode()
            #print(f"[MQTT MESSAGE RECEIVED] Topic: {msg.topic} | Payload: {payload}")
            if self.rfid_callback:
                self.rfid_callback(msg.topic, payload)
        except Exception as e:
            print(f"[MQTT ERROR] Failed to handle message: {e}")

    def connect(self):
        if self.is_connected_flag:
            print("[MQTT INFO] Already connected")
            return True

        try:
            print(f"[MQTT CONNECTING] 🔄 {self.broker_address}:{self.broker_port} (Client ID: {self.client_id})")
            self.client.connect(self.broker_address, self.broker_port, self.keepalive)
            self.client.loop_start()
            time.sleep(1)  # Allow callbacks to run
        except Exception as e:
            print(f"[MQTT ERROR] 🚫 Could not connect: {e}")
            self.is_connected_flag = False
        return self.is_connected_flag

    def is_connected(self):
        return self.is_connected_flag

    def publish(self, topic, payload, qos=0, retain=False):
        if not self.is_connected_flag:
            print("[MQTT WARNING] Not connected to broker. Skipping publish.")
            return None

        if not isinstance(payload, str):
            payload = str(payload)

        result = self.client.publish(topic, payload, qos=qos, retain=retain)
        return result

    def subscribe_to_rfid(self, topic: str, callback):
        if not self.is_connected_flag:
            print("[MQTT WARNING] Cannot subscribe. Not connected.")
            return
        self.rfid_callback = callback
        self.client.subscribe(topic)
        print(f"[MQTT SUBSCRIBED] 📡 Topic: {topic}")

    def disconnect(self):
        if self.is_connected_flag:
            print(f"[MQTT DISCONNECTING] 🔻 Client ID: {self.client_id}")
            self.client.loop_stop()
            self.client.disconnect()
            time.sleep(1)
            self.is_connected_flag = False


# Run as standalone test
if __name__ == '__main__':
    print("🔧 Testing MQTTHandler...")

    TEST_BROKER = os.getenv("MQTT_BROKER_ADDRESS", "localhost")
    TEST_PORT = int(os.getenv("MQTT_BROKER_PORT", 1883))
    TEST_USER = os.getenv("MQTT_USERNAME", "")
    TEST_PASS = os.getenv("MQTT_PASSWORD", "")
    TEST_TOPIC = f"test/mqtthandler/{str(uuid.uuid4())[:8]}"

    handler = MQTTHandler(TEST_BROKER, TEST_PORT,
                          username=TEST_USER,
                          password=TEST_PASS,
                          client_id_prefix="test_client")

    handler.connect()
    time.sleep(2)

    if handler.is_connected():
        print(f"🚀 Publishing to: {TEST_TOPIC}")
        pub_info = handler.publish(TEST_TOPIC, "Hello from updated MQTTHandler!")
        if pub_info:
            pub_info.wait_for_publish()
            print(f"✅ Message published (MID: {pub_info.mid})")
        else:
            print("❌ Failed to publish.")
    else:
        print("❌ Connection failed. Check broker config or credentials.")

    handler.disconnect()
    print("✅ MQTTHandler test complete.")
