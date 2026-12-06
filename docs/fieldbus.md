# The fieldbus: TCP protocol, image packing, PLC code

How a PLC (or a robot cell, an HMI, a test tool) exchanges I/O with the simulated line: the frames on the wire, how
an I/O image is packed, and how to use the structured text the studio generates for one channel. The code:
`studio/fieldbus/tcp.py` (frames, layouts, configs; standard library only), `gateway.py`, `plc_mock.py`,
`st_export.py`, `report.py`.

```
 simulator ──fastmq──> studio:fieldbus.py ──fastmq──> gateway ──TCP :5001──> PLC        (channel "plc")
 (MuJoCo)  <─────────  (inner controller) <─────────  (external) <─TCP :5002── panel     (channel "unloader")
```

The inner controller exchanges the whole line's image with the gateway. The gateway serves one TCP port per
**channel** of `fieldbus.yaml`; each channel has its own input image (simulation → client: sensors, counts,
feedback) and output image (client → simulation: run, speeds, pushes). A client sees only the signals its channel
lists, under the names the channel gives them.

## 1. Frames

Every message, both ways, is one frame:

| bytes | field | value |
|---|---|---|
| 0..3 | magic | `12 34 56 78` |
| 4 | node | the client's node id (`node:` of the channel); the gateway sends 0 |
| 5 | frame type | see below |
| 6..9 | payload length *n* | u32, in the channel's byte order (`endian:`, LE by default) |
| 10..9+*n* | payload | |
| 10+*n*..13+*n* | magic again | `12 34 56 78`: the frame ended where its length said |

So a frame is the payload plus 14 bytes. A receiver scans for the magic, reads the header, waits for the whole frame,
and accepts it only when the trailing magic is there; otherwise it drops one byte and scans again. Garbage or a torn
frame costs only itself; the frames behind it are found. Payloads are at most 64 KiB (`tcp.MAX_PAYLOAD`); a SIMATIC
AX TcpClient takes 4096 bytes, so the ST export refuses a larger image.

| type | name | client → gateway | gateway → client |
|---|---|---|---|
| 1 | `IO` | the output image (exactly the channel's output size) | the input image, every simulation scan |
| 7 | `LAYOUT_CHECK` | u32 inputs fingerprint, u32 inputs size, u32 outputs fingerprint, u32 outputs size | the channel's four values and a verdict byte: 1 both match, 0 they do not, 2 no layout yet (the simulation is not running) |
| 9 | `TEXT` | (not read by the gateway) | UTF-8: why an image was refused (a wrong size, no simulation yet) |
| 12 | `LAYOUT_JSON` | empty: asks for the channel's layouts | their description (JSON): for a client without a config |
| 13 | `HOLD` | empty: asks for the outputs that keep the line as it is | an output image (empty when not known yet) |

Examples, channel `unloader` (node 2, little-endian):

```
HOLD request          12 34 56 78 | 02 | 0D | 00 00 00 00 |                              | 12 34 56 78
LAYOUT_CHECK request  12 34 56 78 | 02 | 07 | 10 00 00 00 | 42 42 4D 6F  0D 00 00 00      | 12 34 56 78
                                                            04 DD 01 48  01 00 00 00
                                           (inputs 6F4D4242, 13 B; outputs 4801DD04, 1 B)
IO from the gateway   12 34 56 78 | 00 | 01 | 0D 00 00 00 | 01 07 00 00 00 00 2F 68 59 00 00 00 00 | 12 34 56 78
IO from the client    12 34 56 78 | 02 | 01 | 01 00 00 00 | 01                           | 12 34 56 78
```

### A session

1. **Connect** to the channel's port (`host:port` of the config). The gateway takes up to 32 clients per port; one more closes the client that has sent nothing for longest.
2. **LAYOUT_CHECK**: send the four values your code was generated with (`FieldbusContract`). Write no outputs until
   the answer's verdict is 1. Verdict 0: your PLC code and the gateway's config differ, regenerate it. Verdict 2: the
   simulation has not started; ask again (plc_mock asks once a second).
3. **HOLD**: ask for your first output image. It is the line as it is now (each conveyor running or not, at its
   speed), so connecting changes nothing. Then change only what your program decides.
4. **Cycle**: on each input `IO` frame, read the inputs, run your logic, send your whole output image as an `IO` frame.
   Send it every cycle, even when nothing changed: it is your current command image. The simulator applies it at its
   next scan.

Cyclic I/O keeps only the newest: the gateway's writer for a slow client drops an image not yet sent when a newer one
comes, so a client that falls behind gets the latest state, never a queue. A client should do the same (use the
newest input frame of a burst).

**Watchdog** (the channel's `watchdog:` in seconds, 0.5 by default, 0 off): once your client has written the
channel's outputs, they go to the **safe state** when it disconnects, or when no output image came for `watchdog`
seconds of both the wall clock and the simulation's time (a paused simulation never trips it). The safe state, as a
real device's substitute values: conveyors, sorters and sources stopped (`run`, `on` 0), pushers home (`push` 0), no
pulses (`refill`, `empty` 0), a robot on `hold`; set speeds, an elevator's level, a sorter's wheel angles and a robot's
grip stay, so nothing moves somewhere new. The gateway says so in a `TEXT` frame and its log. Your next output image
arms it again; after a reconnect HOLD gives the stopped line, so your program starts it again on purpose. If the
gateway itself ends, the simulator does the same for every device a PLC commanded. Send every cycle (4, below).

**Who may write**: the gateway takes an output image only from a connection whose LAYOUT_CHECK matched (verdict 1),
with the channel's `node:` in its frames, and from one client a channel: the first to write, until it disconnects.
Any other is refused with a `TEXT` frame saying why (a second PLC, a stale program, a reader that writes by mistake).

**Reconnect**: after a reconnect do 2 and 3 again. **The simulation restarted** (`clock/t_ns` went back, when the
channel has it): drop your memory and ask HOLD again. **Outputs no channel writes** stay where the line has them (the
gateway holds them); an output belongs to one channel at most.

**Round trip**: a channel with `clock/t_ns` in its inputs and `clock/ack_ns` (and `clock/scan`) in its outputs: copy
them back, and the simulator logs how long a command took (studio's plc_mock does it; 4 ms of simulated time at 1x on
`conveyor_line`).

## 2. Images: packing and unpacking

A channel's image is packed as a whole, in this order:

1. every single `BIT` of every device, eight to a byte, bit 0 first, padded with zero bits to a whole byte;
2. each `BIT` array (a laser banner's beams) from a byte of its own, padded to whole bytes: 16 beams are 2 bytes,
   and `beam[0]` is bit 0 of its first byte;
3. then the values grouped by type: `BYTE`, `WORD`, `INT`, `DWORD`, `DINT`, `REAL`, `LWORD`, `LREAL`, unaligned, in
   the channel's byte order;
4. the `clock` device last (its bits, then its values).

| type | bytes | Python | ST (AX) | address |
|---|---|---|---|---|
| BIT | 1 bit | bool | BOOL | `%IX0.3` / `%QX0.3` |
| BYTE | 1 | unsigned | BYTE | `%IB4` |
| WORD | 2 | unsigned | UINT | `%IW4` |
| INT | 2 | signed | INT | `%IW4` |
| DWORD | 4 | unsigned | UDINT | `%ID4` |
| DINT | 4 | signed | DINT | `%ID4` |
| REAL | 4 | IEEE 754 | REAL | `%ID4` |
| LWORD | 8 | unsigned | ULINT | `%IL4` |
| LREAL | 8 | IEEE 754 | LREAL | `%IL4` |

An array (`"REAL steer[6]"`, a laser banner's `beam[24]`) is its elements in a row: a BIT array in bytes of its own
(rule 2), a value array among its type. A laser banner has 16, 24 or 32 beams: 2, 3 or 4 whole bytes.

Channel `unloader` (`fieldbus.yaml`):

```
inputs: CHUTE: {from: chute_out, type: Chute, fields: [BIT full, "DWORD parcels = count"]}, clock: {type: Clock, fields: [LWORD t_ns]}

offset  type    path               full = TRUE, parcels = 7, t_ns = 1.5 s:
   0.0  BOOL    CHUTE/full         01
     1  DWORD   CHUTE/parcels      07 00 00 00
     5  LWORD   clock/t_ns         00 2F 68 59 00 00 00 00
13 bytes
```

**The fingerprint** is a CRC-32 (zlib's) of every field's `byte.bit:TYPE:path` (bit -1 for a value), joined by `;`:
`0.0:BIT:CHUTE/full;1.-1:DWORD:CHUTE/parcels;5.-1:LWORD:clock/t_ns` → `6F4D4242`. Any change to a name, type, order or
offset changes it, so LAYOUT_CHECK catches a client built for another config. A device's `type:` (PhotoEye, Conveyor,
Source, Robot, Clock ...; the Fieldbus tab writes the simulation's kind of each device) is not in it: it only names the
device's data type in a PLC's code.

In Python (`tcp.py`, all a client needs):

```python
from studio.fieldbus import tcp
chan = tcp.channel("fieldbus.yaml", "unloader")
raw = chan.inputs.pack({"CHUTE": {"full": True, "parcels": 7}, "clock": {"t_ns": 1_500_000_000}})
chan.inputs.unpack(raw)            # {"CHUTE": {"full": True, "parcels": 7}, "clock": {"t_ns": 1500000000}}
chan.inputs.read(raw, "CHUTE/parcels")
print(chan.inputs.table())         # the offset table above
```

The tables, addresses and bit map of every channel: the I/O map (`python -m studio.fieldbus.report
examples/fieldbus_line`, or "Open I/O map" in the web UI's Fieldbus tab), drawn as an assignment list (a row per
byte, bits 7..0, then B, W, DWORD, LWORD).

## 3. The generated PLC code (SIMATIC AX)

A PLC is a client of one channel, so the code is per channel: the Fieldbus tab's "PLC code" (Preview, Download, Save
to project) or

```
python -m studio.fieldbus.st_export examples/fieldbus_line --channel unloader -o unloader.st \
    --vectors unloader_test.st
```

It is in `NAMESPACE Fieldbus.<channel>` (`--namespace` for another) and needs `System.Serialization` and
`System.BitAccess`:

| | what | use |
|---|---|---|
| `TYPE <Type>In`, `<Type>Out` | a STRUCT per device type and direction (`PhotoEyeIn`, `ConveyorOut`: the config's `type:`; without one the device's name, `Eye2In`), each member's byte and bit as a comment; devices of one type with the same fields share it, their bytes and bits then on their lines in the image; a type with several sets of fields names each by what differs, its extra fields (`PhotoEyeCountIn` beside `PhotoEyeIn`) and its array sizes (`LaserBanner16In`, `LaserBanner24In`; `WheelSorter6Out`), numbered only when that is not enough | members of the images |
| `TYPE Inputs`, `Outputs` | the images: a member per device | `inputs.CHUTE.parcels`, `outputs.CHUTE.empty` |
| `DeserializeFromBytes(startOffset, source, value : Inputs)` | the inputs from an IO frame's payload | every input frame |
| `SerializeToBytes(startOffset, value : Outputs, dest)` | the outputs into an IO frame's payload | every cycle |
| `DeserializeFromBytes(startOffset, source, value : Outputs)` | the outputs from a HOLD answer | once per connection |
| `CLASS FieldbusContract` | `PORT`, `NODE`, `INPUTS_SIZE`, `INPUTS_FINGERPRINT`, `OUTPUTS_SIZE`, `OUTPUTS_FINGERPRINT`, `FRAME_IO`, `FRAME_LAYOUT_CHECK`, `FRAME_TEXT`, `FRAME_LAYOUT_JSON`, `FRAME_HOLD` | the connection, the layout check, the frame types |

Each function checks the buffer is long enough (too short: nothing is done, it returns `startOffset`) and returns the
offset after the image. `startOffset` lets them read and write a frame in place: the payload starts at byte 10.
A direction with no signals has no STRUCT and no function (its size is 0 in the contract). A name that is an
IEC 61131-3 keyword or type (in any case) gets an `x`: a source's `on` is the member `onx`, a robot's `program` and
`task` are `programx` and `taskx`; the comment keeps the signal's own name (`// on: byte 0, bit 3`). Regenerate after every
change of the channel (`--check` in CI exits 1 when the file is stale); the test vectors (`--vectors`, AxUnit) check
the serializers against the gateway's own packer.

### A cyclic program

The TCP connection is your platform's (an AX `TcpClient` of the OUC library, as in plc_simulator's AX project). The
framing is 14 bytes; plc_simulator's `MagicFrameCodec` frames the same way. Without one, a frame is written like
this (a sketch; check it against your AX version):

```
USING System.Serialization;
USING Fieldbus.unloader;

// One frame into buf: header, the payload already at byte 10 (SerializeToBytes(UDINT#10, ...)), trailer.
FUNCTION FrameAround : UDINT                           // the frame's length
    VAR_INPUT
        frameType : BYTE;
        node : BYTE;
        payloadLength : UDINT;
    END_VAR
    VAR_IN_OUT
        buf : ARRAY[*] OF BYTE;
    END_VAR
    VAR_TEMP
        o : DINT;
        n : UDINT;
    END_VAR
    o := LOWER_BOUND(buf, 1);
    buf[o] := BYTE#16#12; buf[o + 1] := BYTE#16#34; buf[o + 2] := BYTE#16#56; buf[o + 3] := BYTE#16#78;
    buf[o + 4] := node;
    buf[o + 5] := frameType;
    n := Serialize(UDINT#6, payloadLength, buf, Endianness#Little);
    o := o + DINT#10 + TO_DINT(payloadLength);
    buf[o] := BYTE#16#12; buf[o + 1] := BYTE#16#34; buf[o + 2] := BYTE#16#56; buf[o + 3] := BYTE#16#78;
    FrameAround := UDINT#14 + payloadLength;
END_FUNCTION
```

The program, each cycle (`rx` is a received frame: its type, its payload and the payload's length, from your frame
parser; `tx` a send buffer of at least the output size + 14 bytes):

```
    VAR
        contract : FieldbusContract;
        inputs : Inputs;
        outputs : Outputs;
        checked, held : BOOL;                        // the layout matches; the first outputs came
        check : ARRAY[0..15] OF BYTE;
        tx : ARRAY[0..1023] OF BYTE;
        v : UDINT;
        n : UDINT;
    END_VAR

    IF NOT tcp.IsConnected THEN
        checked := FALSE; held := FALSE;             // a new connection: check and HOLD again
    ELSIF NOT checked THEN                           // 1. the layout check (again until the verdict is 1)
        v := contract.INPUTS_FINGERPRINT;  n := Serialize(UDINT#0,  v, check, Endianness#Little);
        v := contract.INPUTS_SIZE;         n := Serialize(UDINT#4,  v, check, Endianness#Little);
        v := contract.OUTPUTS_FINGERPRINT; n := Serialize(UDINT#8,  v, check, Endianness#Little);
        v := contract.OUTPUTS_SIZE;        n := Serialize(UDINT#12, v, check, Endianness#Little);
        // send check (16 bytes) as a LAYOUT_CHECK frame (contract.FRAME_LAYOUT_CHECK, contract.NODE)
    END_IF;

    IF rx.ready THEN
        IF rx.type = contract.FRAME_LAYOUT_CHECK AND rx.length = 17 THEN
            checked := rx.payload[16] = BYTE#1;      // 0: regenerate the code; 2: the simulation is not running
            // checked and not held: send an empty HOLD frame (contract.FRAME_HOLD)
        ELSIF rx.type = contract.FRAME_HOLD AND TO_UDINT(rx.length) = contract.OUTPUTS_SIZE THEN
            DeserializeFromBytes(startOffset := UDINT#0, source := rx.payload, value := outputs);
            held := TRUE;                            // 2. the line as it is: change only what you decide
        ELSIF rx.type = contract.FRAME_IO AND TO_UDINT(rx.length) = contract.INPUTS_SIZE THEN
            DeserializeFromBytes(startOffset := UDINT#0, source := rx.payload, value := inputs);
            IF checked AND held THEN                 // 3. the logic, then the whole output image
                outputs.CHUTE.empty := inputs.CHUTE.full;
                n := SerializeToBytes(startOffset := UDINT#10, value := outputs, dest := tx);
                n := FrameAround(frameType := contract.FRAME_IO, node := contract.NODE,
                                 payloadLength := contract.OUTPUTS_SIZE, buf := tx);
                tcp.QueueSend(data := tx, dataLength := n);
            END_IF;
        END_IF;
    END_IF;
```

Byte order: the example's `Endianness#Little` is the config's `endian: LE`; the generated functions use the channel's
own. Try a program before the PLC is there: `studio:plc_mock` runs a Python `step(plc)` on the same channel with the
same session (check, HOLD, cycle), and the studio's Fieldbus tab wires it in.
