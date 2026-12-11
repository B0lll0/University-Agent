/*
  ESP32-S3 satellite info node for the Edge AI Campus Assistant  (OPTIONAL part of the brief)

  What it does
  - Joins the campus Wi-Fi (local network only - no internet needed).
  - Connects to the Mosquitto MQTT broker running on the Raspberry Pi.
  - Shows the latest answer from the main kiosk on Serial (or a small screen if you add one).
  - Three buttons send ready-made questions to the Pi brain, which answers over MQTT.

  Topics (must match MQTT_TOPIC_PREFIX in backend/config.py):
    campus/kiosk/ask     <- this node publishes questions
    campus/kiosk/answer  -> this node receives answers
    campus/kiosk/status  -> "online" / "offline" of the Pi

  Libraries: PubSubClient (Nick O'Leary), ArduinoJson (Benoit Blanchon) - Arduino Library Manager.
  Board: "ESP32S3 Dev Module".
  NOTE: written for the prototype; not yet tested on real hardware.
*/

#include <WiFi.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>

const char* WIFI_SSID     = "CAMPUS_KIOSK_LAN";   // local Wi-Fi / Pi hotspot
const char* WIFI_PASSWORD = "change-me";
const char* MQTT_HOST     = "192.168.4.1";        // Raspberry Pi IP
const uint16_t MQTT_PORT  = 1883;
const char* NODE_ID       = "esp32-node-gate1";

const int BTN_PINS[3] = {4, 5, 6};
const char* BTN_QUESTIONS[3] = {
  "What documents are required for admission?",
  "Where is the Faculty of Engineering?",
  "ما هي مصاريف كلية الهندسة؟"
};

WiFiClient net;
PubSubClient mqtt(net);
unsigned long lastPress[3] = {0, 0, 0};

void onMessage(char* topic, byte* payload, unsigned int len) {
  String t(topic);
  if (t.endsWith("/answer")) {
    JsonDocument doc;
    if (deserializeJson(doc, payload, len) == DeserializationError::Ok) {
      Serial.println("\n=== Campus Assistant ===");
      Serial.print("Q: "); Serial.println(doc["question"].as<const char*>());
      Serial.print("A: "); Serial.println(doc["answer"].as<const char*>());
      Serial.printf("(answered in %d ms on the Pi)\n", doc["latency_ms"].as<int>());
    }
  } else if (t.endsWith("/status")) {
    Serial.printf("Pi brain is %.*s\n", len, (char*)payload);
  }
}

void ensureConnected() {
  while (WiFi.status() != WL_CONNECTED) { delay(300); Serial.print("."); }
  while (!mqtt.connected()) {
    if (mqtt.connect(NODE_ID)) {
      mqtt.subscribe("campus/kiosk/answer");
      mqtt.subscribe("campus/kiosk/status");
      Serial.println("\nMQTT connected");
    } else {
      delay(1500);
    }
  }
}

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < 3; i++) pinMode(BTN_PINS[i], INPUT_PULLUP);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setBufferSize(1024);          // answers can be a few hundred bytes (UTF-8 Arabic)
  mqtt.setCallback(onMessage);
}

void loop() {
  ensureConnected();
  mqtt.loop();
  for (int i = 0; i < 3; i++) {
    if (digitalRead(BTN_PINS[i]) == LOW && millis() - lastPress[i] > 1500) {
      lastPress[i] = millis();
      mqtt.publish("campus/kiosk/ask", BTN_QUESTIONS[i]);
      Serial.printf("Asked: %s\n", BTN_QUESTIONS[i]);
    }
  }
}
