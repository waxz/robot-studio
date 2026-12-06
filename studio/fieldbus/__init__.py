"""The fieldbus: the simulation's I/O as raw binary images over framed TCP, for a PLC or any other program
(plc_simulator's protocol). tcp.py: the frames, an image's layout, a server and a client, a channel's config (all a
client needs); devices.py: each device's feedback and commands, the line's whole channel; gateway.py: the
simulation's inner controller (studio/controllers/fieldbus.py, over fastmq) to one TCP port per configured channel;
plc_mock.py: a PLC program as a TCP client of one channel."""
