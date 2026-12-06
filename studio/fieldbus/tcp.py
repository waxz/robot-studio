"""The fieldbus on the wire, in one file with no dependencies (the standard library; PyYAML for a YAML config): what a
TCP client of the simulation (a PLC, a robot cell, studio/fieldbus/plc_mock.py) needs, and the gateway's side of it.

Frames, as plc_simulator's tcp_framed_transport.py puts them on the wire:

    magic 12 34 56 78 | node id (1 byte) | frame type (1 byte) | payload length (4 bytes) | payload | magic again

The length in the channel's byte order ("LE" by default). The trailing magic confirms a frame ended where its length
said; the parser skips anything else a byte at a time until the next magic (garbage, a torn frame), so frames behind
it are never lost. Frame types:

    IO            1   a raw I/O image (Layout, below): inputs from the server, outputs from the client
    LAYOUT_CHECK  7   u32 inputs fingerprint, u32 inputs size, u32 outputs fingerprint, u32 outputs size; the answer
                      adds a byte: 1 when both match the server's (its own four values), 0 not, 2 no layout yet
    TEXT          9   UTF-8 (a log line, a message)
    LAYOUT_JSON  12   empty asks for the server's layouts; the answer is their description (JSON)
    HOLD         13   empty asks for the outputs that keep the line as it is now; the answer is an output image (empty:
                      not known yet), a client's first output image so that connecting changes nothing

TcpServer takes any number of clients; each has a writer thread that keeps only the newest frame of each (type, node)
not yet sent, so a slow client never holds up the simulation or another client (cyclic I/O: the newest image is the
one that matters). TcpClient connects, and reconnects, in the background; both hand received frames to a callback or
keep them for recv().

An image's layout (Layout; as plc_simulator's io_layout.py packs a frame: every single bit first) is packed as a
whole: every single BIT of every device first, eight to a byte, bit 0 first (padded to a whole byte), then each
BIT array from a byte of its own (padded to whole bytes), then
the values grouped by type, unaligned, in the channel's byte order: BYTE 1, WORD 2, INT 2, DWORD 4, DINT 4, REAL 4,
LWORD 8, LREAL 8 (unsigned, signed, IEEE 754); the "clock" device last. So no bit wastes a byte of its own. A field's path is
"device/field" ("eye_1/blocked", "ws/steer[2]"). The fingerprint is a CRC-32 of every field's offset, bit, type and
path: both ends compute it and compare it when they connect (LAYOUT_CHECK).

    layout.pack({"belt_1": {"run": True, "speed": 0.5}, ...}) -> bytes        (missing values: 0)
    layout.unpack(buf) -> {"belt_1": {"run": True, "speed": 0.5}, ...}        (arrays as lists)
    layout.read(buf, "belt_1/speed")                                           (one value, struct.unpack_from)
    print(layout.table())                                                      (offset, type, path: for the PLC side)

A channel (ChannelSpec, from a config file: channels(), channel(), at the end) is one TCP port of the gateway and its
own two layouts: each client sees the fields it is given, under its own names.
"""

from __future__ import annotations

import collections
import socket
import struct
import threading
import time
import zlib
from dataclasses import dataclass, field as _dc_field
from typing import Callable, NamedTuple

MAGIC = b"\x12\x34\x56\x78"
HEADER = 10
TRAILER = 4
MAX_PAYLOAD = 65536
IO, LAYOUT_CHECK, TEXT, LAYOUT_JSON, HOLD = 1, 7, 9, 12, 13
RECV_TIMEOUT = 1.0
MAX_CLIENTS = 32  # per port; a new one past it closes the one silent longest
WATCHDOG = 0.5  # s: a channel's default (both wall clock and simulated time; a paused simulation never trips it)
MAX_PENDING = 64  # request answers queued for a client that does not read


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
        self.last_rx = time.monotonic()  # when it last sent anything: the idlest goes when the server is full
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
            if not latest and len(self._pending) >= MAX_PENDING:  # a client that asks and never reads
                self.dropped += 1
                return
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
            self.last_rx = time.monotonic()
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
            except OSError:  # out of file descriptors (EMFILE) and the like: wait, the listener stays
                if self._stop:
                    return
                time.sleep(0.1)
                continue
            with self._lock:
                idlest = min(self._peers.values(), key=lambda q: q.last_rx) if len(self._peers) >= MAX_CLIENTS else None
            if idlest is not None:  # full: the client that has been silent longest makes room
                print(f"[fieldbus] port {self.port}: {MAX_CLIENTS} clients, closing the idlest ({idlest.conn})", flush=True)
                idlest.close()
            conn, peer = None, None
            try:
                _tune(s)
                with self._lock:
                    conn = self._next
                    self._next += 1
                    peer = self._peers[conn] = _Peer(s, conn, self.endian, self._on_frame, self._gone)
                peer.start()
            except (OSError, RuntimeError) as e:  # no thread for it ("can't start new thread"), a socket gone
                print(f"[fieldbus] port {self.port}: a client refused: {e!r}", flush=True)
                with self._lock:
                    self._peers.pop(conn, None)
                peer.close() if peer is not None else s.close()
                continue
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


# ---- the image: what each byte of a raw buffer is ------------------------------------------------------------------
# type -> (struct code, bytes, PLC type)
TYPES = {"BIT": ("", 0, "BOOL"), "BYTE": ("B", 1, "BYTE"), "WORD": ("H", 2, "WORD"), "DWORD": ("I", 4, "DWORD"),
         "LWORD": ("Q", 8, "LWORD"), "INT": ("h", 2, "INT"), "DINT": ("i", 4, "DINT"), "REAL": ("f", 4, "REAL"),
         "LREAL": ("d", 8, "LREAL")}
_INTS = {"BYTE", "WORD", "DWORD", "LWORD", "INT", "DINT"}


@dataclass(frozen=True)
class Spec:
    """A device kind's field: its type, name, and for an array its length (name[0] .. name[n-1], even n = 1)."""
    type: str
    name: str
    count: int | None = None


@dataclass(frozen=True)
class Field:
    device: str
    name: str            # "speed", or "steer[2]" in an array
    type: str
    byte: int            # offset in the image
    bit: int | None      # 0..7 for a BIT

    @property
    def path(self) -> str:
        return f"{self.device}/{self.name}"


def _clip(t: str, v) -> int:
    code = TYPES[t][0]
    lo, hi = {"B": (0, 255), "H": (0, 65535), "I": (0, 2**32 - 1), "Q": (0, 2**64 - 1), "h": (-2**15, 2**15 - 1),
              "i": (-2**31, 2**31 - 1)}[code]
    return min(hi, max(lo, int(round(v))))


CLOCK = "clock"   # the device that always comes last (its own bits, then its values, in its order)
_VALUE_ORDER = ["BYTE", "WORD", "INT", "DWORD", "DINT", "REAL", "LWORD", "LREAL"]


class Layout:
    """A channel's image in one direction: devices [(id, kind, [Spec])]. Packed as a whole, not device by device:
    every single BIT first (in device and field order, eight to a byte, bit 0 first, padded to a whole byte), then
    each BIT array from a byte of its own (padded to whole bytes: a 16-beam banner is 2 bytes), then the values
    grouped by type (BYTE, WORD, INT, DWORD, DINT, REAL, LWORD, LREAL; in device and field order within a type), then
    the "clock" device's (its BITs, then its values, as declared). No alignment. self.fields are in that order."""

    def __init__(self, devices: list[tuple[str, str, list[Spec]]], endian: str = "LE"):
        self.endian = "LE" if str(endian).upper() == "LE" else "BE"
        self.devices = [(d, k, list(specs)) for d, k, specs in devices]
        for _, _, specs in self.devices:
            for s in specs:
                if s.type not in TYPES:
                    raise ValueError(f"unknown type {s.type!r} ({', '.join(TYPES)})")
        elems = [(dev, s.name, None if s.count is None else i, s.type)
                 for dev, _k, specs in self.devices for s in specs for i in range(s.count or 1)]
        main = [e for e in elems if e[0] != CLOCK]
        tail = [e for e in elems if e[0] == CLOCK]
        rank = {t: i for i, t in enumerate(_VALUE_ORDER)}
        parts = [([e for e in main if e[3] == "BIT"], sorted((e for e in main if e[3] != "BIT"), key=lambda e: rank[e[3]])),
                 ([e for e in tail if e[3] == "BIT"], [e for e in tail if e[3] != "BIT"])]
        fields, keys, slots, fmt = [], [], [], ["<" if self.endian == "LE" else ">"]
        off = k = 0  # byte offset, index in the struct's values
        for bits, vals in parts:
            pos, prev = 0, None  # bit index in the bit bytes; the array the last bit was of
            for dev, n, i, _t in [e for e in bits if e[2] is None] + [e for e in bits if e[2] is not None]:
                if i is not None and (dev, n) != prev:  # an array starts on a byte of its own
                    pos = (pos + 7) // 8 * 8
                prev = (dev, n) if i is not None else None
                fields.append(Field(dev, n if i is None else f"{n}[{i}]", "BIT", off + pos // 8, pos % 8))
                keys.append((dev, n, i))
                slots.append((k + pos // 8, pos % 8))
                pos += 1
            nb = (pos + 7) // 8
            fmt.append("B" * nb)
            off, k = off + nb, k + nb
            for dev, n, i, t in vals:
                fields.append(Field(dev, n if i is None else f"{n}[{i}]", t, off, None))
                keys.append((dev, n, i))
                slots.append((k, None))
                fmt.append(TYPES[t][0])
                off, k = off + TYPES[t][1], k + 1
        self.fields = fields
        self.size = off
        self._struct = struct.Struct("".join(fmt))
        assert self._struct.size == self.size
        self._keys, self._slots, self._nraw = keys, slots, k
        self._counts = {(dev, s.name): s.count for dev, _k, specs in self.devices for s in specs if s.count is not None}
        self._by_path = {f.path: f for f in fields}
        self.fingerprint = zlib.crc32(";".join(f"{f.byte}.{-1 if f.bit is None else f.bit}:{f.type}:{f.path}"
                                               for f in fields).encode())

    # ---- the simulator's side and the PLC's: a whole image ----------------------------------------------------------
    def pack(self, values: dict[str, dict]) -> bytes:
        """{device: {field: value}} -> the image; arrays as lists; what is missing is 0 (False)."""
        flat = []
        for dev, n, i in self._keys:
            v = (values.get(dev) or {}).get(n)
            if i is not None:
                v = v[i] if v is not None and i < len(v) else None
            flat.append(v)
        return self.pack_flat(flat)

    def unpack(self, buf) -> dict[str, dict]:
        """The image -> {device: {field: value}}; arrays as lists."""
        if len(buf) != self.size:
            raise ValueError(f"an image of {len(buf)} bytes, the layout has {self.size}")
        out: dict[str, dict] = {dev: {} for dev, _k, _s in self.devices}
        for (dev, n, i), v in zip(self._keys, self.flat(buf)):
            d = out[dev]
            if i is None:
                d[n] = v
            else:
                arr = d.get(n)
                if arr is None:
                    arr = d[n] = [None] * self._counts[(dev, n)]
                arr[i] = v
        return out

    # ---- flat: one value per field, in self.fields' order (the gateway maps fields between layouts) ---------------
    def flat(self, buf) -> list:
        raw = self._struct.unpack(buf)
        return [raw[i] if b is None else bool(raw[i] >> b & 1) for i, b in self._slots]

    def pack_flat(self, values) -> bytes:
        args = [0] * self._nraw
        for (i, b), f, v in zip(self._slots, self.fields, values):
            if b is not None:
                if v:
                    args[i] |= 1 << b
            elif f.type in _INTS:
                args[i] = _clip(f.type, v or 0)
            else:
                args[i] = float(v or 0.0)
        return self._struct.pack(*args)

    # ---- one value, as a PLC reads it ---------------------------------------------------------------------------------
    def field(self, path: str) -> Field:
        return self._by_path[path]

    def read(self, buf, path: str):
        f = self._by_path[path]
        if f.bit is not None:
            return bool(buf[f.byte] >> f.bit & 1)
        return struct.unpack_from(self._struct.format[0] + TYPES[f.type][0], buf, f.byte)[0]

    # ---- for the other side ------------------------------------------------------------------------------------------
    def describe(self) -> dict:
        """The layout as data (JSON): what LAYOUT_JSON answers."""
        return {"endian": self.endian, "size": self.size, "fingerprint": self.fingerprint,
                "devices": [{"id": d, "kind": k, "fields": [[s.type, s.name, s.count] for s in specs]}
                            for d, k, specs in self.devices]}

    @classmethod
    def from_description(cls, doc: dict) -> "Layout":
        return cls([(d["id"], d["kind"], [Spec(*f) for f in d["fields"]]) for d in doc["devices"]], doc.get("endian", "LE"))

    def table(self, title: str = "") -> str:
        """Offset table: byte.bit, PLC type, path."""
        lines = [f"{title}{' ' if title else ''}{self.size} bytes, {self.endian}, layout {self.fingerprint:08X}",
                 f"{'offset':>8}  {'type':6}  path"]
        for f in self.fields:
            at = f"{f.byte}.{f.bit}" if f.bit is not None else f"{f.byte}"
            lines.append(f"{at:>8}  {TYPES[f.type][2]:6}  {f.path}")
        return "\n".join(lines)


def check_payload(channel, endian: str = "LE", verdict: int | None = None) -> bytes:
    """A LAYOUT_CHECK payload for a channel (anything with .inputs and .outputs layouts), with the server's verdict
    when answering."""
    return check_layouts(channel.inputs, channel.outputs, endian, verdict)


def check_layouts(inputs, outputs, endian: str = "LE", verdict: int | None = None) -> bytes:
    s = struct.Struct(("<" if endian == "LE" else ">") + "IIII")
    body = s.pack(inputs.fingerprint, inputs.size, outputs.fingerprint, outputs.size)
    return body if verdict is None else body + bytes((verdict,))


def read_check(payload: bytes, endian: str = "LE") -> tuple[tuple[int, int, int, int], int | None]:
    s = struct.Struct(("<" if endian == "LE" else ">") + "IIII")
    vals = s.unpack_from(payload)
    return vals, (payload[16] if len(payload) > 16 else None)


# ---- a channel's definition: its port and its own two images (a config file the gateway and the client share) ---------
#
#   host: 127.0.0.1                 # the gateway listens here (0.0.0.0: every interface); clients connect here
#   endian: LE                      # every channel's, unless it says otherwise
#   channels:
#     plc:                          # a TCP client: a PLC, a robot cell, a test tool
#       port: 5001
#       node: 1                     # the client's node id in its frames
#       inputs:                     # simulation -> this client: its devices and fields, in this order
#         eye_2: {type: PhotoEye, fields: [BIT blocked, DWORD count]}   # the simulation's eye_2/blocked, eye_2/count
#         sorter_1: {type: WheelSorter, fields: ["REAL steer[6]"]}      # an array (quoted: [ ] in a YAML list)
#         clock: [LWORD t_ns, DWORD scan]                               # no type: the device's own
#       outputs:                    # this client -> simulation
#         lift_1: {type: Elevator, fields: [BIT run, WORD level]}
#     unloader:
#       port: 5002
#       inputs:
#         CHUTE: {from: chute_out, type: Chute, fields: [BIT full, "DWORD parcels = count"]}   # names of its own
#       outputs:
#         CHUTE: {from: chute_out, type: Chute, fields: [BIT empty]}
#
# A device's type (the studio writes the simulation's kind: PhotoEye, Conveyor, Source, Robot ...) names its data
# type in a PLC's code (st_export: devices of one type with the same fields share one STRUCT, PhotoEyeIn); it is not in
# the image or its fingerprint.
# A field is "TYPE name", "TYPE name[n]" or either with "= source": the simulation's field it is (in the device's
# `from`, or "device/field"); without one, the field of the same name. The types are the image's (BIT .. LREAL); a
# value is converted to the channel's type (a REAL level as a WORD: rounded). An output of the simulation belongs to
# one channel at most; the gateway keeps the others where the line has them.
@dataclass
class ChannelSpec:
    name: str
    port: int
    inputs: Layout | None              # None: the simulation's whole layout (the gateway without a config)
    outputs: Layout | None
    sources: dict[str, str] = _dc_field(default_factory=dict)   # input field path -> the simulation's field path
    targets: dict[str, str] = _dc_field(default_factory=dict)   # output field path -> the simulation's field path
    host: str = "127.0.0.1"
    node: int = 1
    endian: str = "LE"
    watchdog: float = WATCHDOG  # s: no outputs for this long (or the writer gone): its outputs to the safe state; 0 off

    def describe(self) -> dict:
        return {"name": self.name, "inputs": self.inputs.describe() if self.inputs else None,
                "outputs": self.outputs.describe() if self.outputs else None}


def parse_field(text: str) -> tuple[Spec, str | None]:
    """ "REAL steer[6] = sorter_1/steer" -> (Spec("REAL", "steer", 6), "sorter_1/steer")."""
    head, _, src = str(text).partition("=")
    parts = head.split()
    if len(parts) != 2:
        raise ValueError(f"a field is 'TYPE name' or 'TYPE name[n]' (and '= source'), not {text!r}")
    t, name = parts[0].upper(), parts[1]
    if t not in TYPES:
        raise ValueError(f"{text!r}: unknown type {t} ({', '.join(TYPES)})")
    count = None
    if name.endswith("]"):
        name, _, n = name[:-1].partition("[")
        count = int(n)
        if count < 1:
            raise ValueError(f"{text!r}: an array of {count}")
    if not name.replace("_", "a").isalnum():
        raise ValueError(f"{text!r}: a name is letters, digits and _")
    return Spec(t, name, count), (src.strip() or None)


def _side(doc: dict | None, endian: str, where: str) -> tuple[Layout, dict[str, str]]:
    devices, sources = [], {}
    for dev, d in (doc or {}).items():
        dev = str(dev)
        if isinstance(d, dict):
            sim_dev, items, kind = str(d.get("from", dev)), d.get("fields") or [], str(d.get("type") or "")
            if kind and not (kind[0].isalpha() and kind.replace("_", "a").isalnum()):
                raise ValueError(f"{where}/{dev}: a type is a name (letters, digits and _), not {kind!r}")
        else:
            sim_dev, items, kind = dev, d or [], ""
        specs = []
        for item in items:
            try:
                s, src = parse_field(item)
            except ValueError as e:
                raise ValueError(f"{where}/{dev}: {e}") from None
            specs.append(s)
            src = src or s.name
            src = src if "/" in src else f"{sim_dev}/{src}"
            if s.count is None:
                sources[f"{dev}/{s.name}"] = src
            elif src.endswith("]"):
                raise ValueError(f"{where}/{dev}/{s.name}: an array's source is an array (no index)")
            else:
                sources.update({f"{dev}/{s.name}[{i}]": f"{src}[{i}]" for i in range(s.count)})
        devices.append((dev, kind, specs))  # kind: the config's type ("" when it has none)
    return Layout(devices, endian), sources


def load_config(path) -> dict:
    """A config file: YAML (needs PyYAML) or JSON."""
    import json
    from pathlib import Path

    text = Path(path).expanduser().read_text()
    if str(path).endswith(".json"):
        return json.loads(text)
    import yaml

    return yaml.safe_load(text) or {}


def channels(config) -> list[ChannelSpec]:
    """Every channel of a config (a file's path, or what load_config read)."""
    doc = load_config(config) if not isinstance(config, dict) else config
    host, endian = str(doc.get("host", "127.0.0.1")), str(doc.get("endian", "LE"))
    out, ports = [], {}
    for name, c in (doc.get("channels") or {}).items():
        c = c or {}
        e = str(c.get("endian", endian))
        wd = float(c.get("watchdog", doc.get("watchdog", WATCHDOG)))
        if wd < 0:
            raise ValueError(f"channel {name}: watchdog {wd} (seconds, 0: off)")
        if e not in ("LE", "BE"):
            raise ValueError(f"channel {name}: endian {e!r} (LE or BE)")
        if "port" not in c:
            raise ValueError(f"channel {name}: no port")
        port = int(c["port"])
        if port in ports:
            raise ValueError(f"channels {ports[port]} and {name}: the same port {port}")
        ports[port] = name
        ins, src = _side(c.get("inputs"), e, f"{name}/inputs")
        outs, dst = _side(c.get("outputs"), e, f"{name}/outputs")
        out.append(ChannelSpec(str(name), port, ins, outs, src, dst, str(c.get("host", host)), int(c.get("node", 1)), e, wd))
    if not out:
        raise ValueError("no channels")
    return out


def channel(config, name: str | None = None) -> ChannelSpec:
    """One channel of a config: by name, or the only one."""
    chans = channels(config)
    if name is None:
        if len(chans) > 1:
            raise ValueError(f"which channel? {', '.join(c.name for c in chans)}")
        return chans[0]
    for c in chans:
        if c.name == name:
            return c
    raise ValueError(f"no channel {name!r} (the config has {', '.join(c.name for c in chans)})")
