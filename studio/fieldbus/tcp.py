"""Framed TCP between the simulation and a PLC (or any two programs: a PLC and a robot cell), as plc_simulator's
tcp_framed_transport.py puts it on the wire:

    magic 12 34 56 78 | node id (1 byte) | frame type (1 byte) | payload length (4 bytes) | payload | magic again

The length in the channel's byte order ("LE" by default). The trailing magic confirms a frame ended where its length
said; the parser skips anything else a byte at a time until the next magic (garbage, a torn frame), so frames behind
it are never lost. Frame types:

    IO            1   a raw I/O image (studio/fieldbus/layout.py): inputs from the server, outputs from the client
    LAYOUT_CHECK  7   u32 inputs fingerprint, u32 inputs size, u32 outputs fingerprint, u32 outputs size; the answer
                      adds a byte: 1 when both match the server's (its own four values), 0 not, 2 no layout yet
    TEXT          9   UTF-8 (a log line, a message)
    LAYOUT_JSON  12   empty asks for the server's layouts; the answer is their description (JSON)

TcpServer takes any number of clients; each has a writer thread that keeps only the newest frame of each (type, node)
not yet sent, so a slow client never holds up the simulation or another client (cyclic I/O: the newest image is the
one that matters). TcpClient connects, and reconnects, in the background; both hand received frames to a callback or
keep them for recv().
"""

from __future__ import annotations

import collections
import socket
import struct
import threading
import time
from typing import Callable, NamedTuple

MAGIC = b"\x12\x34\x56\x78"
HEADER = 10
TRAILER = 4
MAX_PAYLOAD = 65536
IO, LAYOUT_CHECK, TEXT, LAYOUT_JSON = 1, 7, 9, 12
RECV_TIMEOUT = 1.0


class Frame(NamedTuple):
    node: int
    type: int
    payload: bytes
    conn: int = 0   # the server's id of the client it came from


def pack(payload: bytes, type: int, node: int = 0, endian: str = "LE") -> bytes:
    if not (0 <= node <= 255 and 0 <= type <= 255):
        raise ValueError("node and type are one byte each")
    if len(payload) > MAX_PAYLOAD:
        raise ValueError(f"a payload of {len(payload)} bytes (at most {MAX_PAYLOAD})")
    return b"".join((MAGIC, bytes((node, type)), struct.pack("<I" if endian == "LE" else ">I", len(payload)), payload, MAGIC))


class StreamParser:
    """Bytes in, frames out (feed() returns the complete ones); resynchronises on anything that is not a frame."""

    def __init__(self, endian: str = "LE", max_payload: int = MAX_PAYLOAD):
        self._len = struct.Struct("<I" if endian == "LE" else ">I")
        self._max = max_payload
        self.buf = bytearray()
        self.skipped = 0   # bytes dropped while resynchronising

    def feed(self, data: bytes, conn: int = 0) -> list[Frame]:
        buf = self.buf
        buf += data
        out = []
        while True:
            start = buf.find(MAGIC)
            if start < 0:
                keep = min(len(buf), len(MAGIC) - 1)  # a magic may be cut at the end
                self.skipped += len(buf) - keep
                del buf[:len(buf) - keep]
                break
            if start:
                self.skipped += start
                del buf[:start]
            if len(buf) < HEADER:
                break
            n = self._len.unpack_from(buf, 6)[0]
            if n > self._max:
                self.skipped += 1
                del buf[:1]
                continue
            total = HEADER + n + TRAILER
            if len(buf) < total:
                break
            if buf[total - TRAILER:total] != MAGIC:
                self.skipped += 1
                del buf[:1]
                continue
            out.append(Frame(buf[4], buf[5], bytes(buf[HEADER:HEADER + n]), conn))
            del buf[:total]
        return out


def _tune(s: socket.socket) -> None:
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # small cyclic frames: no Nagle delay
    s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    s.settimeout(RECV_TIMEOUT)


class _Peer:
    """One connection: a receive thread (frames to on_frame) and a writer thread (the newest frame per kind)."""

    def __init__(self, sock: socket.socket, conn: int, endian: str, on_frame, on_close):
        self.sock, self.conn, self.endian = sock, conn, endian
        self.address = None
        try:
            self.address = sock.getpeername()
        except OSError:
            pass
        self._on_frame, self._on_close = on_frame, on_close
        self._cond = threading.Condition()
        self._pending: dict = {}
        self.closed = False
        self.sent = self.received = self.dropped = 0
        self.parser = StreamParser(endian)
        self._threads = [threading.Thread(target=self._rx, daemon=True), threading.Thread(target=self._tx, daemon=True)]

    def start(self) -> "_Peer":
        for t in self._threads:
            t.start()
        return self

    def send(self, payload: bytes, type: int, node: int = 0, latest: bool = True) -> None:
        """Queued for the writer; latest: replaces a frame of the same (type, node) not sent yet."""
        data = pack(payload, type, node, self.endian)
        with self._cond:
            if self.closed:
                return
            key = (type, node) if latest else (type, node, time.monotonic_ns())
            if key in self._pending:
                self.dropped += 1
                del self._pending[key]
            self._pending[key] = data
            self._cond.notify()

    def _tx(self) -> None:
        while True:
            with self._cond:
                while not self._pending and not self.closed:
                    self._cond.wait()
                if self.closed:
                    return
                batch = list(self._pending.values())
                self._pending.clear()
            try:
                self.sock.sendall(b"".join(batch))
                self.sent += len(batch)
            except OSError:
                self.close()
                return

    def _rx(self) -> None:
        while not self.closed:
            try:
                data = self.sock.recv(65536)
            except socket.timeout:
                continue
            except OSError:
                break
            if not data:
                break
            for f in self.parser.feed(data, self.conn):
                self.received += 1
                try:
                    self._on_frame(f)
                except Exception as e:  # a handler's error must not end the connection
                    print(f"[fieldbus] frame handler failed: {e!r}", flush=True)
        self.close()

    def close(self) -> None:
        with self._cond:
            if self.closed:
                return
            self.closed = True
            self._cond.notify_all()
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()
        self._on_close(self)


class _Inbox:
    """Frames kept for recv() when there is no callback."""

    def __init__(self, keep: int = 1024):
        self._q: collections.deque = collections.deque(maxlen=keep)
        self._cond = threading.Condition()

    def put(self, f: Frame) -> None:
        with self._cond:
            self._q.append(f)
            self._cond.notify_all()

    def get(self, timeout: float = 0.0) -> Frame | None:
        end = time.monotonic() + timeout
        with self._cond:
            while not self._q:
                left = end - time.monotonic()
                if left <= 0:
                    return None
                self._cond.wait(left)
            return self._q.popleft()


class TcpServer:
    """Listens on host:port; on_frame(frame) for every frame from any client (frame.conn says which); send() to all,
    send_to() one. on_connect(conn) / on_disconnect(conn) when they come and go."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5001, on_frame: Callable[[Frame], None] | None = None,
                 endian: str = "LE", on_connect=None, on_disconnect=None):
        self.endian = endian
        self._inbox = _Inbox()
        self._on_frame = on_frame or self._inbox.put
        self._on_connect, self._on_disconnect = on_connect, on_disconnect
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(8)
        self._sock.settimeout(0.2)
        self.port = self._sock.getsockname()[1]
        self._peers: dict[int, _Peer] = {}
        self._lock = threading.Lock()
        self._next = 1
        self._stop = False
        self._thread = threading.Thread(target=self._accept, daemon=True)
        self._thread.start()

    def _accept(self) -> None:
        while not self._stop:
            try:
                s, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            _tune(s)
            with self._lock:
                conn = self._next
                self._next += 1
                peer = self._peers[conn] = _Peer(s, conn, self.endian, self._on_frame, self._gone)
            peer.start()
            if self._on_connect:
                self._on_connect(conn)

    def _gone(self, peer: _Peer) -> None:
        with self._lock:
            known = self._peers.pop(peer.conn, None) is not None
        if known and self._on_disconnect:
            self._on_disconnect(peer.conn)

    @property
    def clients(self) -> list[int]:
        with self._lock:
            return list(self._peers)

    def peer(self, conn: int) -> _Peer | None:
        with self._lock:
            return self._peers.get(conn)

    def send(self, payload: bytes, type: int = IO, node: int = 0) -> int:
        """To every client (the newest per type and node); how many."""
        with self._lock:
            peers = list(self._peers.values())
        for p in peers:
            p.send(payload, type, node)
        return len(peers)

    def send_to(self, conn: int, payload: bytes, type: int, node: int = 0, latest: bool = True) -> bool:
        p = self.peer(conn)
        if p is None:
            return False
        p.send(payload, type, node, latest)
        return True

    def recv(self, timeout: float = 0.0) -> Frame | None:
        return self._inbox.get(timeout)

    def close(self) -> None:
        """Stops listening (the port is free when it returns) and drops every client."""
        self._stop = True
        try:
            self._sock.shutdown(socket.SHUT_RDWR)  # wakes a thread blocked in accept()
        except OSError:
            pass
        self._thread.join(timeout=1.0)
        try:
            self._sock.close()
        except OSError:
            pass
        with self._lock:
            peers = list(self._peers.values())
        for p in peers:
            p.close()


class TcpClient:
    """Connects to host:port and keeps connecting (every `retry` s) while it is not; on_frame(frame) or recv()."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5001, on_frame: Callable[[Frame], None] | None = None,
                 endian: str = "LE", retry: float = 0.5, on_connect=None):
        self.host, self.port, self.endian, self.retry = host, port, endian, retry
        self._inbox = _Inbox()
        self._on_frame = on_frame or self._inbox.put
        self._on_connect = on_connect
        self._peer: _Peer | None = None
        self._stop = False
        self.connects = 0
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop:
            p = self._peer
            if p is not None and not p.closed:
                time.sleep(0.05)
                continue
            self._ready.clear()
            try:
                s = socket.create_connection((self.host, self.port), timeout=2.0)
            except OSError:
                time.sleep(self.retry)
                continue
            _tune(s)
            self._peer = _Peer(s, 0, self.endian, self._on_frame, lambda _p: self._ready.clear()).start()
            self.connects += 1
            self._ready.set()
            if self._on_connect:
                self._on_connect()

    @property
    def connected(self) -> bool:
        p = self._peer
        return p is not None and not p.closed

    def wait_connected(self, timeout: float) -> bool:
        return self._ready.wait(timeout)

    def send(self, payload: bytes, type: int = IO, node: int = 0, latest: bool = True) -> bool:
        p = self._peer
        if p is None or p.closed:
            return False
        p.send(payload, type, node, latest)
        return True

    def recv(self, timeout: float = 0.0) -> Frame | None:
        return self._inbox.get(timeout)

    def close(self) -> None:
        self._stop = True
        if self._peer is not None:
            self._peer.close()


def check_payload(channel, endian: str = "LE", verdict: int | None = None) -> bytes:
    """A LAYOUT_CHECK payload for a channel (studio/fieldbus/devices.py), with the server's verdict when answering."""
    return check_layouts(channel.inputs, channel.outputs, endian, verdict)


def check_layouts(inputs, outputs, endian: str = "LE", verdict: int | None = None) -> bytes:
    s = struct.Struct(("<" if endian == "LE" else ">") + "IIII")
    body = s.pack(inputs.fingerprint, inputs.size, outputs.fingerprint, outputs.size)
    return body if verdict is None else body + bytes((verdict,))


def read_check(payload: bytes, endian: str = "LE") -> tuple[tuple[int, int, int, int], int | None]:
    s = struct.Struct(("<" if endian == "LE" else ">") + "IIII")
    vals = s.unpack_from(payload)
    return vals, (payload[16] if len(payload) > 16 else None)
