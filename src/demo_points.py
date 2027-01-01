# Demo: a few joint moves, then touch a list of points with the stylus
import time
import numpy as np
from MyRobot import MyRobot

joint_poses = [           # DH angles [deg]
    (0, 90, 0, 0),        # home
    (45, 60, -30, -30),
]
points = [                # stylus tip (x, y, z) [mm]
    (150,    0, 10),
    (  0,  150, 10),
    (  0, -150, 10),
]
pitch = -90               # stylus pointing down [deg]
lift = 30.0               # height above each point [mm]
dwell = 1.0               # pause at each point [s]

robot = MyRobot()
try:
    print("Joint angles [deg]:", np.round(robot.read_joint_angles(), 1))

    for pose in joint_poses:
        q = robot.move_j(*pose)
        print(pose, "-> measured [deg]:", np.round(q, 1))

    for (x, y, z) in points:
        try:
            robot.move_c(x, y, z + lift, pitch_deg=pitch)  # above the point
            robot.move_c(x, y, z, pitch_deg=pitch)         # onto the point
            print((x, y, z), "-> measured tip [mm]:", np.round(robot.read_ee_position(), 1))
            time.sleep(dwell)
            robot.move_c(x, y, z + lift, pitch_deg=pitch)  # back up
        except ValueError as e:                            # unreachable
            print((x, y, z), "skipped:", e)

    robot.home()
finally:
    robot.close()
