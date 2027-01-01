# Camera check: click a pixel to get its position on the ring-top plane.
# Used to set CAM_ROLL_DEG, measure Z_TABLE and check scale and pointing.
import numpy as np
import cv2

import robot_params as P
import vision
from MyRobot import MyRobot

# Settings
SURVEY = (100, 0, 120)  # stylus tip [mm], pointing down
HOVER_MM = 10.0         # key G: hover height above the ring tops [mm]

HELP = """
=== Camera check ===  (click in the image window first, so it gets the key presses)
 T      measure the table height: measure the gap stylus tip -> table with a ruler, type it in the terminal
 click  print the base-frame position of that pixel on the plane Z_TABLE + RING_HEIGHT
        (and the distance to the previous click -> scale check on the checkerboard)
 G      move the stylus above the last clicked point (pointing check), then press S
 S      back to the survey pose
 Q      quit
Arrows: where the model thinks +x0 (red, away from the robot) and +y0 (green) are on the table.
If an object pushed away from the robot does not move along the red arrow, change CAM_ROLL_DEG.
"""

robot = MyRobot()
K, dist, size = vision.load_intrinsics()
cap = vision.open_camera()
z_plane = P.Z_TABLE + P.RING_HEIGHT  # ring-top plane [mm]
q = robot.move_c(*SURVEY, pitch_deg=-90)  # measured angles [deg]
clicks = []  # (u, v, point)
print(HELP)
print(f"Z_TABLE = {P.Z_TABLE} mm, ring-top plane z = {z_plane} mm (edit in robot_params.py)")


def on_mouse(event, u, v, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    try:
        p = vision.pixel_to_base(u, v, q, z_plane, K, dist)
    except ValueError as e:
        print(e)
        return
    msg = f"pixel ({u}, {v}) -> x = {p[0]:.1f}, y = {p[1]:.1f}, z = {p[2]:.1f} mm"
    if clicks:
        msg += f"   | distance to previous click: {np.linalg.norm(p - clicks[-1][2]):.1f} mm"
    print(msg)
    clicks.append((u, v, p))


cv2.namedWindow("camera")
cv2.setMouseCallback("camera", on_mouse)
img = vision.grab(cap)
if img.shape[1::-1] != size:
    print(f"WARNING: image size {img.shape[1::-1]} != calibrated size {size} -> intrinsics invalid")

while True:
    ok, img = cap.read()
    if not ok:
        break
    view = img.copy()
    cx, cy = K[0, 2], K[1, 2]
    cv2.drawMarker(view, (int(cx), int(cy)), (255, 255, 255), cv2.MARKER_CROSS, 20, 1)  # principal point
    try:
        # base-frame x0 and y0 axes drawn on the table
        p0 = vision.pixel_to_base(cx, cy, q, z_plane, K, dist)
        for axis, col in ((np.array([30.0, 0, 0]), (0, 0, 255)), (np.array([0, 30.0, 0]), (0, 255, 0))):
            a = vision.base_to_pixel(p0, q, K, dist)
            b = vision.base_to_pixel(p0 + axis, q, K, dist)
            cv2.arrowedLine(view, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), col, 2, tipLength=0.2)
    except ValueError:
        pass
    for u, v, _ in clicks:
        cv2.circle(view, (u, v), 4, (0, 255, 255), -1)
    cv2.putText(view, "T table | click point | G go | S survey | Q quit", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    cv2.imshow("camera", view)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("t"):
        z_tip = robot.read_ee_position()[2]
        h = float(input(f"stylus tip is at z = {z_tip:.1f} mm (model). Measured gap tip -> table [mm]: "))
        print(f"\n  -> put in robot_params.py:  Z_TABLE = {z_tip - h:.1f}\n  then restart this script\n")
    elif key == ord("g") and clicks:
        x, y, _ = clicks[-1][2]
        try:
            robot.move_c(x, y, z_plane + HOVER_MM + 20, pitch_deg=-90)
            q = robot.move_c(x, y, z_plane + HOVER_MM, pitch_deg=-90)
            print(f"stylus at ({x:.1f}, {y:.1f}), {HOVER_MM} mm above the ring tops -> look at the miss, then S")
        except ValueError as e:
            print("cannot go there:", e)
        clicks.clear()
        vision.grab(cap)
    elif key == ord("s"):
        q = robot.move_c(*SURVEY, pitch_deg=-90)
        clicks.clear()
        vision.grab(cap)

cap.release()
cv2.destroyAllWindows()
robot.home()
robot.close()
