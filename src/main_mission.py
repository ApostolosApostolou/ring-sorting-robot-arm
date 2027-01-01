# Main mission: detect a ring, insert the stylus, drag the ring to the good or bad drop point, repeat
#   python main_mission.py   (Q in the image window = quit)
import time
import numpy as np
import cv2

import robot_params as P
import kinematics as kin
import vision
from detect_rings import detect, draw
from MyRobot import MyRobot

# Settings
HOVER = (100, 0, 120)  # stylus tip [mm] where the camera looks for rings
APPROACH_MM = 20.0     # height above the ring top before going down [mm]
INSERT_Z = 4.0         # tip height above the table while dragging [mm]
DWELL_S = 0.5          # pause in the hole before dragging [s]
DOWN_SPEED = 15.0      # peak speed into / out of the hole [mm/s]
DRAG_SPEED = 50.0      # peak speed while dragging [mm/s]
# drop points (x, y) [mm], outside the camera view
DROP = {"good": (115, 115), "bad": (115, -120)}
STILL_S = 2.0          # ring must be still this long before the robot moves [s]
STILL_MM = 1.5         # still = centre moves less than this [mm]
EMPTY_FRAMES = 10      # frames without a ring = view is clear


def line_ok(p0, p1, n=30):
    # True if the whole line p0 -> p1 is reachable
    try:
        for s in np.linspace(0, 1, n):
            MyRobot.check_limits(np.degrees(kin.ik(*(np.asarray(p0) + s * (np.asarray(p1) - p0)), -np.pi / 2)))
        return True
    except ValueError:
        return False


def sort_ring(robot, center, slot):
    # insert the stylus at center, drag to slot at constant height, lift out
    x, y, z_top = center
    z_in, z_up = P.Z_TABLE + INSERT_Z, z_top + APPROACH_MM
    a, b, c, d = (x, y, z_up), (x, y, z_in), (*slot, z_in), (*slot, z_up)
    if not (line_ok(a, b) and line_ok(b, c) and line_ok(c, d)):  # check before moving
        print("ring or drop point out of reach -> skipped")
        return None
    robot.move_c(*a, pitch_deg=-90)                   # above the ring
    robot.move_line(*b, speed=DOWN_SPEED)             # straight down into the hole
    time.sleep(DWELL_S)
    path = robot.move_line(*c, speed=DRAG_SPEED)      # drag at constant height
    robot.move_line(*d, speed=DOWN_SPEED)             # straight up out of the hole
    return path


def path_errors(path, p0, p1):
    # max height and sideways error [mm] of the measured path from the line p0 -> p1
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    u = (p1[:2] - p0[:2]) / np.linalg.norm(p1[:2] - p0[:2])  # line direction
    rel = path[:, :2] - p0[:2]
    side = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])       # distance from the line
    return np.abs(path[:, 2] - p0[2]).max(), side.max()


K, dist, _ = vision.load_intrinsics()
cap = vision.open_camera()
robot = MyRobot()
try:
    q = robot.move_c(*HOVER, pitch_deg=-90)  # measured angles at the hover pose
    vision.grab(cap)
    state = "wait_ring"   # wait_ring -> sort -> wait_empty -> wait_ring
    still, t_still, empty, n_done = [], 0.0, 0, 0
    print("Waiting for a ring ... (Q in the image window = quit)")

    while True:
        ok, img = cap.read()
        if not ok:
            raise IOError("camera read failed")
        rings = detect(img, q, K, dist)

        held = 0.0  # time the ring has been still [s]
        if state == "wait_ring":
            now = time.time()
            if not rings:
                still = []
            elif not still or np.linalg.norm(rings[0]["center"][:2] - still[0][:2]) > STILL_MM:
                still, t_still = [rings[0]["center"]], now                  # new ring or it moved
            else:
                still.append(rings[0]["center"])
            held = now - t_still if still else 0.0
            if held >= STILL_S:
                r = rings[0]
                r["center"] = np.mean(still, axis=0)  # average over the still period
                kind = "good" if r["verdict"] == "good" else "bad"
                x, y, _ = r["center"]
                print(f"ring {n_done + 1}: {r['verdict']}, OD {r['od']:.1f} mm, at ({x:.1f}, {y:.1f}) mm -> {kind} zone")
                cv2.imshow("mission", draw(img, rings))
                cv2.waitKey(1)
                slot = DROP[kind]
                path = sort_ring(robot, r["center"], slot)
                if path is not None:
                    n_done += 1
                    z_in = P.Z_TABLE + INSERT_Z
                    dz, side = path_errors(path, (x, y, z_in), (*slot, z_in))
                    print(f"   dragged to {slot}: max height error {dz:.1f} mm, max sideways error {side:.1f} mm")
                q = robot.move_c(*HOVER, pitch_deg=-90)
                vision.grab(cap)                          # drop old frames
                state, still, empty = "wait_empty", [], 0
                continue

        elif state == "wait_empty":
            empty = 0 if rings else empty + 1
            if empty >= EMPTY_FRAMES:
                state = "wait_ring"
                print("Waiting for a ring ...")

        view = draw(img, rings)
        if state == "wait_ring":
            msg = f"ring still {held:.1f}/{STILL_S:.0f} s" if still else "waiting for a ring"
        else:
            msg = "waiting for a clear view"
        cv2.putText(view, f"{msg} | sorted: {n_done} | Q quit", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        cv2.imshow("mission", view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
    robot.home()
    robot.close()
