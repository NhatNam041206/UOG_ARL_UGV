"""MQTT publisher sink targeting the ESP32 motion module (full implementation in P7.4)."""

from __future__ import annotations

from typing import Literal

from leafbot.core.config import StrictConfig
from leafbot.core.registry import SINKS
from leafbot.core.types import FrameResult


class MqttSinkConfig(StrictConfig):
    """Strict configuration schema for the MQTT output sink."""

    type: Literal["mqtt"] = "mqtt"
    topic: str = "leafbot/vision/leaves"
    host: str = "localhost"
    port: int = 1883


@SINKS.register("mqtt", config_model=MqttSinkConfig)
class MqttSink:
    """Stub MQTT sink registration (full publisher with reconnect implemented in P7.4)."""

    name = "mqtt"
    config_model = MqttSinkConfig

    def __init__(self, cfg: MqttSinkConfig) -> None:
        self.cfg = cfg

    def write(self, result: FrameResult) -> None:
        raise NotImplementedError("MqttSink is implemented in phase P7.4.")

    def close(self) -> None:
        """No connection opened in P1 stub."""
