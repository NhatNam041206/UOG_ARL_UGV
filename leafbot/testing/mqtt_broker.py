"""Minimal in-process MQTT 3.1.1 broker for tests and the smoke run (P7.4).

Scope (deliberately small, sockets only): CONNECT/CONNACK, SUBSCRIBE/SUBACK, UNSUBSCRIBE/UNSUBACK,
PUBLISH (QoS 0 and 1, delivered at QoS 0), PUBACK, PINGREQ/PINGRESP, DISCONNECT. Topic filters use
the `+` and `#` wildcards. It is not a production broker: no retained messages, no persistence, no
authentication, no QoS 2. Real Mosquitto is checked separately (BLOCKED on this machine).

`stop()` closes every client socket, so clients see a real connection drop, and `start()` can bind
the same port again to simulate a broker restart.
"""

from __future__ import annotations

import socket
import threading
from dataclasses import dataclass, field

PACKET_CONNECT = 1
PACKET_CONNACK = 2
PACKET_PUBLISH = 3
PACKET_PUBACK = 4
PACKET_SUBSCRIBE = 8
PACKET_SUBACK = 9
PACKET_UNSUBSCRIBE = 10
PACKET_UNSUBACK = 11
PACKET_PINGREQ = 12
PACKET_PINGRESP = 13
PACKET_DISCONNECT = 14


class _ProtocolError(Exception):
    pass


def encode_remaining_length(length: int) -> bytes:
    """MQTT variable-length integer encoding (1 to 4 bytes)."""
    if length < 0 or length > 268_435_455:
        raise ValueError(f"remaining length out of range: {length}")
    out = bytearray()
    while True:
        byte = length % 128
        length //= 128
        if length > 0:
            byte |= 0x80
        out.append(byte)
        if length == 0:
            return bytes(out)


def _topic_matches(topic_filter: str, topic: str) -> bool:
    f_levels = topic_filter.split("/")
    t_levels = topic.split("/")
    for i, f in enumerate(f_levels):
        if f == "#":
            return True
        if i >= len(t_levels):
            return False
        if f != "+" and f != t_levels[i]:
            return False
    return len(f_levels) == len(t_levels)


@dataclass
class _Connection:
    sock: socket.socket
    send_lock: threading.Lock = field(default_factory=threading.Lock)
    filters: set[str] = field(default_factory=set)
    client_id: str = ""


class MiniMqttBroker:
    """Socket-based MQTT 3.1.1 broker that records every published message."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self.host = host
        self.port = port
        self._server: socket.socket | None = None
        self._connections: list[_Connection] = []
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self._running = False
        self.received: list[tuple[str, bytes]] = []
        self.connect_count = 0

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> int:
        """Bind and listen (port 0 picks a free port). Returns the bound port."""
        if self._running:
            raise RuntimeError("broker already running")
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self.port))
        srv.listen(16)
        self._server = srv
        self.port = srv.getsockname()[1]
        self._running = True
        accept = threading.Thread(target=self._accept_loop, name="mqtt-accept", daemon=True)
        accept.start()
        self._threads.append(accept)
        return self.port

    def stop(self) -> None:
        """Stop listening and drop every client connection."""
        self._running = False
        if self._server is not None:
            # Windows does not reliably wake a blocked accept() on close: poke it once.
            try:
                socket.create_connection((self.host, self.port), timeout=0.5).close()
            except OSError:
                pass
            try:
                self._server.close()
            except OSError:
                pass
            self._server = None
        with self._lock:
            conns = list(self._connections)
            self._connections.clear()
        for conn in conns:
            _hard_close(conn.sock)
        for thread in self._threads:
            thread.join(timeout=2.0)
        self._threads.clear()

    def __enter__(self) -> MiniMqttBroker:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # ------------------------------------------------------------------ server loops
    def _accept_loop(self) -> None:
        srv = self._server
        while self._running and srv is not None:
            try:
                sock, _addr = srv.accept()
            except OSError:
                break
            conn = _Connection(sock=sock)
            with self._lock:
                self._connections.append(conn)
            thread = threading.Thread(
                target=self._serve, args=(conn,), name="mqtt-client", daemon=True
            )
            thread.start()
            self._threads.append(thread)

    def _serve(self, conn: _Connection) -> None:
        try:
            while self._running:
                packet = _read_packet(conn.sock)
                if packet is None:
                    break
                ptype, flags, body = packet
                self._handle(conn, ptype, flags, body)
        except (OSError, _ProtocolError):
            pass
        finally:
            with self._lock:
                if conn in self._connections:
                    self._connections.remove(conn)
            _hard_close(conn.sock)

    def _send(self, conn: _Connection, data: bytes) -> None:
        with conn.send_lock:
            conn.sock.sendall(data)

    def _handle(self, conn: _Connection, ptype: int, flags: int, body: bytes) -> None:
        if ptype == PACKET_CONNECT:
            self._on_connect(conn, body)
        elif ptype == PACKET_SUBSCRIBE:
            self._on_subscribe(conn, body)
        elif ptype == PACKET_UNSUBSCRIBE:
            self._on_unsubscribe(conn, body)
        elif ptype == PACKET_PUBLISH:
            self._on_publish(conn, flags, body)
        elif ptype == PACKET_PINGREQ:
            self._send(conn, bytes([PACKET_PINGRESP << 4, 0]))
        elif ptype == PACKET_DISCONNECT:
            raise _ProtocolError("client disconnected")
        elif ptype == PACKET_PUBACK:
            return
        else:
            raise _ProtocolError(f"unsupported packet type {ptype}")

    def _on_connect(self, conn: _Connection, body: bytes) -> None:
        proto, pos = _read_str(body, 0)
        if proto != "MQTT" or len(body) < pos + 4:
            raise _ProtocolError("bad CONNECT")
        level = body[pos]
        if level != 4:
            # CONNACK 0x01: unacceptable protocol version
            self._send(conn, bytes([PACKET_CONNACK << 4, 2, 0, 1]))
            raise _ProtocolError("unsupported protocol level")
        pos += 4  # level, connect flags, keep-alive
        client_id, _ = _read_str(body, pos)
        conn.client_id = client_id
        with self._lock:
            self.connect_count += 1
        self._send(conn, bytes([PACKET_CONNACK << 4, 2, 0, 0]))

    def _on_subscribe(self, conn: _Connection, body: bytes) -> None:
        pid = int.from_bytes(body[0:2], "big")
        pos = 2
        granted: list[int] = []
        while pos < len(body):
            topic_filter, pos = _read_str(body, pos)
            pos += 1  # requested QoS byte (granted as QoS 0)
            conn.filters.add(topic_filter)
            granted.append(0)
        payload = pid.to_bytes(2, "big") + bytes(granted)
        self._send(
            conn, bytes([PACKET_SUBACK << 4]) + encode_remaining_length(len(payload)) + payload
        )

    def _on_unsubscribe(self, conn: _Connection, body: bytes) -> None:
        pid = int.from_bytes(body[0:2], "big")
        pos = 2
        while pos < len(body):
            topic_filter, pos = _read_str(body, pos)
            conn.filters.discard(topic_filter)
        self._send(conn, bytes([PACKET_UNSUBACK << 4, 2]) + pid.to_bytes(2, "big"))

    def _on_publish(self, conn: _Connection, flags: int, body: bytes) -> None:
        qos = (flags >> 1) & 0x03
        topic, pos = _read_str(body, 0)
        pid = None
        if qos > 0:
            pid = int.from_bytes(body[pos : pos + 2], "big")
            pos += 2
        payload = body[pos:]
        with self._lock:
            self.received.append((topic, payload))
            targets = [
                c for c in self._connections if any(_topic_matches(f, topic) for f in c.filters)
            ]
        for target in targets:
            try:
                self._send(target, _publish_packet(topic, payload))
            except OSError:
                continue
        if qos == 1 and pid is not None:
            self._send(conn, bytes([PACKET_PUBACK << 4, 2]) + pid.to_bytes(2, "big"))


def _publish_packet(topic: str, payload: bytes) -> bytes:
    topic_b = topic.encode("utf-8")
    body = len(topic_b).to_bytes(2, "big") + topic_b + payload
    return bytes([PACKET_PUBLISH << 4]) + encode_remaining_length(len(body)) + body


def _read_str(buf: bytes, pos: int) -> tuple[str, int]:
    if pos + 2 > len(buf):
        raise _ProtocolError("truncated string length")
    n = int.from_bytes(buf[pos : pos + 2], "big")
    end = pos + 2 + n
    if end > len(buf):
        raise _ProtocolError("truncated string")
    return buf[pos + 2 : end].decode("utf-8"), end


def _recv_exact(sock: socket.socket, n: int) -> bytes | None:
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_packet(sock: socket.socket) -> tuple[int, int, bytes] | None:
    first = _recv_exact(sock, 1)
    if first is None:
        return None
    header = first[0]
    multiplier = 1
    length = 0
    for _ in range(4):
        raw = _recv_exact(sock, 1)
        if raw is None:
            return None
        length += (raw[0] & 0x7F) * multiplier
        if not raw[0] & 0x80:
            break
        multiplier *= 128
    else:
        raise _ProtocolError("remaining length too long")
    body = _recv_exact(sock, length) if length else b""
    if body is None:
        return None
    return header >> 4, header & 0x0F, body


def _hard_close(sock: socket.socket) -> None:
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass
