"""P7.4 MQTT sink against the in-process MQTT 3.1.1 test broker (sockets), including reconnect."""

from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Callable

import numpy as np
import paho.mqtt.client as mqtt
import pytest
from pydantic import ValidationError

from leafbot.core.config import PipelineConfig
from leafbot.core.registry import SINKS, register_builtin_plugins
from leafbot.core.types import Detection, Frame, FrameResult
from leafbot.sinks.mqtt import MqttSink, MqttSinkConfig
from leafbot.testing.mqtt_broker import MiniMqttBroker, encode_remaining_length

TOPIC = "leafbot/vision/leaves"


def _result(frame_id: int) -> FrameResult:
    frame = Frame(
        image=np.zeros((480, 640, 3), dtype=np.uint8),
        frame_id=frame_id,
        timestamp=frame_id / 10.0,
        session_id="mqtt-test",
        camera_id="cam0",
    )
    det = Detection(box_xyxy=(100.0, 100.0, 160.0, 160.0), score_raw=0.9, score_cal=0.8, track_id=1)
    return FrameResult(
        frame=frame,
        detections=[det],
        frame_status="ok",
        frame_reject_reason=None,
        timings_ms={"total": 1.0},
        backend="test",
    )


def _wait_for(cond: Callable[[], bool], timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.02)
    return cond()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _Subscriber:
    """paho subscriber that (re)subscribes on every connect, like a real motion module."""

    def __init__(self, port: int) -> None:
        self.messages: list[dict] = []
        self.subscribed = threading.Event()
        self._lock = threading.Lock()
        self.client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id="test-subscriber",
            protocol=mqtt.MQTTv311,
        )
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_subscribe = self._on_subscribe
        self.client.on_message = self._on_message
        self.client.reconnect_delay_set(min_delay=1, max_delay=1)
        self.client.connect_async("127.0.0.1", port, keepalive=5)
        self.client.loop_start()

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):  # type: ignore[no-untyped-def]
        client.subscribe(TOPIC, qos=0)

    def _on_disconnect(self, client, userdata, flags, reason_code, properties=None):  # type: ignore[no-untyped-def]
        self.subscribed.clear()

    def _on_subscribe(self, client, userdata, mid, reason_codes, properties=None):  # type: ignore[no-untyped-def]
        self.subscribed.set()

    def _on_message(self, client, userdata, msg):  # type: ignore[no-untyped-def]
        with self._lock:
            self.messages.append({"topic": msg.topic, "payload": json.loads(msg.payload)})

    def frame_ids(self) -> list[int]:
        with self._lock:
            return [m["payload"]["frame_id"] for m in self.messages]

    def close(self) -> None:
        self.client.disconnect()
        self.client.loop_stop()


# ------------------------------------------------------------------ protocol oracles


def test_remaining_length_encoding_matches_mqtt_spec_examples() -> None:
    assert encode_remaining_length(0) == b"\x00"
    assert encode_remaining_length(127) == b"\x7f"
    assert encode_remaining_length(128) == b"\x80\x01"
    assert encode_remaining_length(16383) == b"\xff\x7f"
    assert encode_remaining_length(16384) == b"\x80\x80\x01"
    with pytest.raises(ValueError):
        encode_remaining_length(268_435_456)


def test_broker_answers_raw_mqtt_packets_connect_subscribe_ping() -> None:
    """Independent of paho: raw CONNECT, SUBSCRIBE, PINGREQ bytes and the expected answers."""
    with MiniMqttBroker() as broker:
        with socket.create_connection(("127.0.0.1", broker.port), timeout=5) as s:
            client_id = b"raw"
            var = b"\x00\x04MQTT\x04\x02\x00\x3c" + len(client_id).to_bytes(2, "big") + client_id
            s.sendall(b"\x10" + encode_remaining_length(len(var)) + var)
            assert s.recv(4) == b"\x20\x02\x00\x00"  # CONNACK, accepted
            topic = TOPIC.encode()
            sub_body = b"\x00\x07" + len(topic).to_bytes(2, "big") + topic + b"\x00"
            s.sendall(b"\x82" + encode_remaining_length(len(sub_body)) + sub_body)
            assert s.recv(5) == b"\x90\x03\x00\x07\x00"  # SUBACK, pid 7, QoS 0 granted
            s.sendall(b"\xc0\x00")
            assert s.recv(2) == b"\xd0\x00"  # PINGRESP


# ------------------------------------------------------------------ round trip


def test_sink_publishes_schema_1_record_to_leaves_topic_via_socket_broker() -> None:
    with MiniMqttBroker() as broker:
        port = broker.port
        sub = _Subscriber(port)
        sink = MqttSink(MqttSinkConfig(host="127.0.0.1", port=port, topic=TOPIC))
        try:
            assert _wait_for(lambda: sub.subscribed.is_set(), 10.0)
            assert sink.wait_until_connected(10.0)
            for fid in range(3):
                sink.write(_result(fid))
            assert _wait_for(lambda: len(sub.frame_ids()) == 3, 10.0)
            assert sub.frame_ids() == [0, 1, 2]
            first = sub.messages[0]
            assert first["topic"] == TOPIC
            assert first["payload"]["schema"] == 1
            assert first["payload"]["leaves"][0]["id"] == 1
            assert first["payload"]["leaves"][0]["box"] == [100.0, 100.0, 160.0, 160.0]
            assert sink.sent_count == 3
            assert sink.failed_count == 0
            assert [t for t, _ in broker.received] == [TOPIC] * 3
        finally:
            sink.close()
            sub.close()


def test_sink_is_registered_and_validates_config_through_pipeline_schema() -> None:
    register_builtin_plugins()
    assert "mqtt" in SINKS
    cfg = PipelineConfig.model_validate(
        {
            "detector": {"type": "dummy"},
            "sinks": [{"type": "mqtt", "host": "10.0.0.5", "port": 1884}],
        }
    )
    assert cfg.sinks[0].type == "mqtt"
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate(
            {"detector": {"type": "dummy"}, "sinks": [{"type": "mqtt", "port": 70000}]}
        )
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate(
            {"detector": {"type": "dummy"}, "sinks": [{"type": "mqtt", "bogus": True}]}
        )


# ------------------------------------------------------------------ reconnect


def test_sink_reconnects_after_broker_restart_and_delivers_queued_records() -> None:
    broker = MiniMqttBroker()
    port = broker.start()
    sub = _Subscriber(port)
    sink = MqttSink(
        MqttSinkConfig(
            host="127.0.0.1",
            port=port,
            topic=TOPIC,
            reconnect_min_s=0.2,
            reconnect_max_s=0.5,
            queue_size=64,
        )
    )
    restarted: MiniMqttBroker | None = None
    try:
        assert _wait_for(lambda: sub.subscribed.is_set(), 10.0)
        assert sink.wait_until_connected(10.0)
        for fid in range(3):
            sink.write(_result(fid))
        assert _wait_for(lambda: len(sub.frame_ids()) == 3, 10.0)

        broker.stop()
        assert _wait_for(lambda: not sink.connected, 10.0), "sink must notice the drop"

        # Broker is down: writes must return immediately and queue the records.
        t0 = time.perf_counter()
        for fid in range(3, 8):
            sink.write(_result(fid))
        down_elapsed = time.perf_counter() - t0
        assert down_elapsed < 1.0
        assert sink.queued == 5

        restarted = MiniMqttBroker(port=port)
        assert restarted.start() == port
        assert _wait_for(lambda: sink.connected, 15.0), "sink must reconnect"
        assert _wait_for(lambda: sub.subscribed.is_set(), 15.0), "subscriber resubscribes"

        # QoS 0 has no replay: a record published before the subscriber has re-subscribed is seen
        # by the broker but not forwarded to it. So the reconnect is checked at the broker: the five
        # queued records reach the restarted broker first, in order.
        def _broker_frame_ids() -> list[int]:
            return [json.loads(payload)["frame_id"] for _, payload in restarted.received]

        assert _wait_for(lambda: _broker_frame_ids()[:5] == [3, 4, 5, 6, 7], 15.0)
        sink.write(_result(8))
        assert _wait_for(lambda: 8 in sub.frame_ids(), 15.0)
        assert sub.frame_ids()[-1] == 8
        assert sink.connect_events >= 2
    finally:
        sink.close()
        sub.close()
        broker.stop()
        if restarted is not None:
            restarted.stop()


# ------------------------------------------------------------------ dead broker never blocks


def test_dead_broker_never_blocks_writes_and_drops_oldest() -> None:
    port = _free_port()  # nothing listens here
    sink = MqttSink(
        MqttSinkConfig(
            host="127.0.0.1",
            port=port,
            topic=TOPIC,
            queue_size=50,
            reconnect_min_s=0.2,
            reconnect_max_s=0.5,
        )
    )
    try:
        t0 = time.perf_counter()
        for fid in range(1000):
            sink.write(_result(fid))
        elapsed = time.perf_counter() - t0
        assert elapsed < 2.0, f"1000 writes to a dead broker took {elapsed:.3f}s"
        assert sink.connected is False
        assert sink.queued == 50
        assert sink.dropped_count == 950
        oldest_queued = json.loads(list(sink._queue.queue)[0])["frame_id"]
        assert oldest_queued == 950  # the oldest records were dropped, the newest kept
    finally:
        sink.close()


def test_sink_rejects_inverted_reconnect_delays() -> None:
    with pytest.raises(ValueError, match="reconnect_max_s"):
        MqttSink(MqttSinkConfig(port=1883, reconnect_min_s=5.0, reconnect_max_s=1.0))


def test_sink_close_with_dead_broker_returns_promptly() -> None:
    sink = MqttSink(MqttSinkConfig(host="127.0.0.1", port=_free_port(), queue_size=10))
    sink.write(_result(0))
    t0 = time.perf_counter()
    sink.close()
    assert time.perf_counter() - t0 < 5.0
