"""MQTT output sink for the motion module (P7.4).

Publishes the schema-1 record of `jsonl.frame_result_to_record` (design plan 2.3) to one topic,
`leafbot/vision/leaves` by default.

Design:
- `write()` never blocks on the network. It serializes the record and puts it into a bounded
  in-memory queue. When the queue is full the OLDEST record is dropped and counted, so a dead broker
  costs memory only up to `queue_size` and never stalls the pipeline.
- paho-mqtt runs its own network thread (`connect_async` + `loop_start`). It retries the first
  connection and reconnects after a drop, with a delay between `reconnect_min_s` and
  `reconnect_max_s`. Messages are published only while connected.
- QoS 0 by default (the motion module reads the newest state; stale frames are not useful). QoS 1 is
  available per config. A queued record is not lost when the broker drops, it waits in the queue.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
import uuid
from typing import Any, Literal

import paho.mqtt.client as mqtt
from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import SINKS
from leafbot.core.types import FrameResult
from leafbot.sinks.jsonl import frame_result_to_record


class MqttSinkConfig(StrictConfig):
    """Strict configuration schema for the MQTT output sink."""

    type: Literal["mqtt"] = "mqtt"
    topic: str = "leafbot/vision/leaves"
    host: str = "localhost"
    port: int = Field(default=1883, ge=1, le=65535)
    qos: Literal[0, 1] = 0
    queue_size: int = Field(default=256, ge=1)
    keepalive_s: int = Field(default=30, ge=1)
    reconnect_min_s: float = Field(default=0.5, gt=0.0)
    reconnect_max_s: float = Field(default=5.0, gt=0.0)
    client_id: str | None = None
    username: str | None = None
    password_env: str | None = None  # name of an environment variable holding the password


@SINKS.register("mqtt", config_model=MqttSinkConfig)
class MqttSink:
    """Non-blocking MQTT publisher with a bounded drop-oldest queue and automatic reconnect."""

    name = "mqtt"
    config_model = MqttSinkConfig

    def __init__(self, cfg: MqttSinkConfig) -> None:
        if cfg.reconnect_max_s < cfg.reconnect_min_s:
            raise ValueError("reconnect_max_s must be >= reconnect_min_s")
        self.cfg = cfg
        self._queue: queue.Queue[str] = queue.Queue(maxsize=cfg.queue_size)
        self._pending: str | None = None
        self._connected = threading.Event()
        self._stop = threading.Event()
        self._counter_lock = threading.Lock()
        self.sent_count = 0
        self.dropped_count = 0
        self.failed_count = 0
        self.connect_events = 0

        client_id = cfg.client_id or f"leafbot-{uuid.uuid4().hex[:8]}"
        self._client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id=client_id,
            protocol=mqtt.MQTTv311,
        )
        if cfg.username is not None:
            password = os.environ.get(cfg.password_env) if cfg.password_env else None
            self._client.username_pw_set(cfg.username, password)
        self._client.reconnect_delay_set(
            min_delay=int(max(1, round(cfg.reconnect_min_s))),
            max_delay=int(max(1, round(cfg.reconnect_max_s))),
        )
        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect

        self._client.connect_async(cfg.host, cfg.port, keepalive=cfg.keepalive_s)
        self._client.loop_start()

        self._worker = threading.Thread(target=self._publish_loop, name="mqtt-sink", daemon=True)
        self._worker.start()

    # ------------------------------------------------------------------ callbacks
    def _on_connect(
        self,
        client: mqtt.Client,
        userdata: Any,
        flags: Any,
        reason_code: Any,
        properties: Any = None,
    ) -> None:
        failed = bool(getattr(reason_code, "is_failure", reason_code != 0))
        if not failed:
            self._connected.set()
            with self._counter_lock:
                self.connect_events += 1

    def _on_disconnect(
        self,
        client: mqtt.Client,
        userdata: Any,
        flags: Any,
        reason_code: Any,
        properties: Any = None,
    ) -> None:
        self._connected.clear()

    # ------------------------------------------------------------------ public API
    @property
    def connected(self) -> bool:
        """True while the broker connection is up."""
        return self._connected.is_set()

    @property
    def queued(self) -> int:
        """Records waiting to be published (queue plus the one record held by the worker)."""
        return self._queue.qsize() + (0 if self._pending is None else 1)

    def write(self, result: FrameResult) -> None:
        """Serialize the frame record and enqueue it; never waits on the network."""
        payload = json.dumps(frame_result_to_record(result), ensure_ascii=True)
        try:
            self._queue.put_nowait(payload)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                pass
            with self._counter_lock:
                self.dropped_count += 1
            self._queue.put_nowait(payload)

    def wait_until_connected(self, timeout: float) -> bool:
        """Block up to `timeout` seconds for the connection (for tests and startup checks)."""
        return self._connected.wait(timeout)

    def wait_until_drained(self, timeout: float) -> bool:
        """Block until the queue is empty and nothing is in flight, or the timeout expires."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._queue.empty() and self._inflight_zero():
                return True
            time.sleep(0.01)
        return False

    def _inflight_zero(self) -> bool:
        return self._queue.unfinished_tasks == 0

    def _publish_loop(self) -> None:
        # At most one record is taken from the queue at a time and held in `_pending` until it is
        # sent, so a connection drop that happens right after the take does not lose it.
        while not self._stop.is_set():
            if self._pending is None:
                if not self._connected.wait(timeout=0.1):
                    continue
                try:
                    self._pending = self._queue.get(timeout=0.1)
                except queue.Empty:
                    continue
            if not self._connected.wait(timeout=0.1):
                continue
            try:
                info = self._client.publish(self.cfg.topic, self._pending, qos=self.cfg.qos)
                rc = int(info.rc)
            except (OSError, ValueError):
                rc = -1
            if rc == mqtt.MQTT_ERR_NO_CONN:
                self._connected.wait(timeout=0.05)
                continue  # keep the record and retry on the next connection
            self._pending = None
            with self._counter_lock:
                if rc == mqtt.MQTT_ERR_SUCCESS:
                    self.sent_count += 1
                else:
                    self.failed_count += 1
            self._queue.task_done()

    def close(self) -> None:
        """Flush for up to 1 s, then stop the worker and disconnect."""
        self.wait_until_drained(timeout=1.0)
        self._stop.set()
        self._worker.join(timeout=2.0)
        try:
            self._client.disconnect()
        finally:
            self._client.loop_stop()
