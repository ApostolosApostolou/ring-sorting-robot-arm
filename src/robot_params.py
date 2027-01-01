# Robot and camera parameters (measured on the real robot where noted)
import numpy as np

# DH geometry [mm] (D1 measured on the robot, nominal 50)
D1, A2, A3, A4 = 69.0, 93.0, 93.0, 50.0

# Joint mapping: motor_deg = sign * q_deg + offset_deg, motor_deg = ticks * 300/1023
JOINT_SIGNS = np.array([1, 1, 1, 1])
JOINT_OFFSETS_DEG = np.array([150.0, 60.0, 150.0, 150.0])  # motor angle at q = 0

# Joint limits [deg]
JOINT_LIMITS_DEG = np.array([[-90, 90], [-60, 240], [-140, 140], [-140, 140]])

HOME_DEG = np.array([0.0, 90.0, 0.0, 0.0])  # arm straight up

# Servos
MOTOR_IDS = [1, 2, 3, 4]
DEVICENAME = "/dev/ttyACM0"  # serial port, e.g. "COM3" on Windows, "/dev/tty.usbmodem..." on macOS
BAUDRATE = 1_000_000
SPEED = 0.1              # moving speed, fraction of max (0, 1]
TORQUE = 1.0             # torque limit, fraction of max (0, 1]
COMPLIANCE_MARGIN = 1    # dead band [ticks]
COMPLIANCE_SLOPE = 32    # lower = stiffer

# Camera frame {5} in the stylus frame {4} [mm]
T45 = np.array([[1, 0, 0, -26.0],   # measured on the robot
                [0, 1, 0, 23.0],
                [0, 0, 1, 0.0],
                [0, 0, 0, 1.0]])

# Camera
CAMERA_INDEX = 2             # number of the USB camera (N in /dev/videoN on Linux)
FRAME_W, FRAME_H = 640, 480  # image size [px]
CAM_ROLL_DEG = 90            # camera rotation about its optical axis

# Work surface
Z_TABLE = -8.2               # table height in the base frame [mm] (camera_check.py, key T)
RING_HEIGHT = 6.0            # ring top above the table [mm]
