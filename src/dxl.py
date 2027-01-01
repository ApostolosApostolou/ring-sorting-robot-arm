# Dynamixel bus for the AX-12A servos (protocol 1.0), raw register values
from dynamixel_sdk import PortHandler, PacketHandler, GroupSyncWrite

COMM_SUCCESS = 0

# AX-12A control table addresses
TORQUE_ENABLE = 24          # 1 byte
CW_COMPLIANCE_MARGIN = 26   # 1 byte, dead band [ticks]
CCW_COMPLIANCE_MARGIN = 27  # 1 byte
CW_COMPLIANCE_SLOPE = 28    # 1 byte
CCW_COMPLIANCE_SLOPE = 29   # 1 byte
GOAL_POSITION = 30          # 2 bytes [ticks]
MOVING_SPEED = 32           # 2 bytes, 0 = max speed
TORQUE_LIMIT = 34           # 2 bytes, 0..1023
PRESENT_POSITION = 36       # 2 bytes [ticks]


class Bus:
    def __init__(self, device, baudrate):
        self.port = PortHandler(device)
        self.pkt = PacketHandler(1.0)
        if not self.port.openPort():
            raise IOError(f"cannot open {device} (robot plugged in? maybe /dev/ttyACM1)")
        if not self.port.setBaudRate(baudrate):
            raise IOError(f"cannot set baudrate {baudrate}")

    def _check(self, res, err, what):
        if res != COMM_SUCCESS:
            raise IOError(f"{what}: {self.pkt.getTxRxResult(res)}")
        if err != 0:
            raise IOError(f"{what}: {self.pkt.getRxPacketError(err)}")

    def write1(self, dxl_id, addr, value):
        res, err = self.pkt.write1ByteTxRx(self.port, dxl_id, addr, int(value))
        self._check(res, err, f"write1 id={dxl_id} addr={addr}")

    def write2(self, dxl_id, addr, value):
        res, err = self.pkt.write2ByteTxRx(self.port, dxl_id, addr, int(value))
        self._check(res, err, f"write2 id={dxl_id} addr={addr}")

    def read2(self, dxl_id, addr):
        value, res, err = self.pkt.read2ByteTxRx(self.port, dxl_id, addr)
        self._check(res, err, f"read2 id={dxl_id} addr={addr}")
        return value

    def sync_write2(self, addr, ids, values):
        # one packet for all servos, so they start together
        gsw = GroupSyncWrite(self.port, self.pkt, addr, 2)
        for dxl_id, v in zip(ids, values):
            v = int(v)
            gsw.addParam(dxl_id, [v & 0xFF, (v >> 8) & 0xFF])
        res = gsw.txPacket()
        if res != COMM_SUCCESS:
            raise IOError(f"sync write addr={addr}: {self.pkt.getTxRxResult(res)}")

    def close(self):
        self.port.closePort()
