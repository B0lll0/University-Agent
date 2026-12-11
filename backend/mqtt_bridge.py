"""Optional MQTT bridge for ESP32-S3 satellite kiosks (project brief: "Microcontroller Nodes").

When MQTT_BROKER is set (normally the Mosquitto broker running on the same Raspberry Pi),
every answered question is published so small ESP32-S3 screens around campus can show
"what students are asking" / the latest answer, and can send their own questions back.

Topics (prefix = MQTT_TOPIC_PREFIX, default "campus/kiosk"):
    <prefix>/answer     <- Pi publishes {"question", "answer", "lang", "latency_ms"}
    <prefix>/status     <- Pi publishes "online" (retained)
    <prefix>/ask        -> ESP32 nodes publish a question; the Pi answers on <prefix>/answer

Everything stays on the local campus network: the broker is local, nothing goes to the internet.
If paho-mqtt is not installed or no broker is configured, this module does nothing.
"""

from __future__ import annotations

import json
import threading
from typing import Any, Callable, Dict, Optional

from backend.config import MQTT_BROKER, MQTT_PORT, MQTT_TOPIC_PREFIX

_client: Any = None
_lock = threading.Lock()


def _get_client() -> Any:
    global _client
    if not MQTT_BROKER:
        return None
    with _lock:
        if _client is not None:
            return _client
        try:
            import paho.mqtt.client as mqtt  # type: ignore
        except ImportError:
            return None
        try:
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="campus-edge-pi")
            client.will_set(f"{MQTT_TOPIC_PREFIX}/status", "offline", retain=True)
            client.connect(MQTT_BROKER, MQTT_PORT, keepalive=30)
            client.loop_start()
            client.publish(f"{MQTT_TOPIC_PREFIX}/status", "online", retain=True)
            _client = client
        except Exception:
            _client = None
        return _client


def publish_answer(question: str, result: Dict[str, Any]) -> None:
    client = _get_client()
    if client is None:
        return
    payload = {
        "question": question[:200],
        "answer": str(result.get("answer", ""))[:600],
        "lang": "ar" if any("؀" <= ch <= "ۿ" for ch in question) else "en",
        "latency_ms": result.get("latency_ms"),
    }
    try:
        client.publish(f"{MQTT_TOPIC_PREFIX}/answer", json.dumps(payload, ensure_ascii=False), qos=0)
    except Exception:
        pass


def listen_for_node_questions(answer_fn: Callable[[str], Dict[str, Any]]) -> Optional[str]:
    """Let ESP32 nodes ask questions over MQTT. answer_fn(question) -> /api/ask style result."""
    client = _get_client()
    if client is None:
        return None

    def _on_message(_c: Any, _u: Any, msg: Any) -> None:
        question = msg.payload.decode("utf-8", errors="ignore").strip()
        if question:
            publish_answer(question, answer_fn(question))

    client.subscribe(f"{MQTT_TOPIC_PREFIX}/ask")
    client.on_message = _on_message
    return f"{MQTT_TOPIC_PREFIX}/ask"
