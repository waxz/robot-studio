"""The fieldbus: the simulation's I/O as raw binary images over framed TCP, for a PLC or any other program
(plc_simulator's protocol). layout.py: an image's bytes; devices.py: each device's feedback and commands, a line's
channel; tcp.py: the frames, a server and a client; gateway.py: the simulation's inner controller
(studio/controllers/fieldbus.py, over fastmq) to TCP; plc_mock.py: a PLC program as a TCP client."""
