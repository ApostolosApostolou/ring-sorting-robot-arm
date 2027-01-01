# Take photos of rings from the survey pose -> data/rings/ (+ joint angles in poses.csv)
#   python capture_rings.py   (SPACE = save, Q = quit)
import os
import csv
import time
import numpy as np
import cv2

import vision
from MyRobot import MyRobot

# Settings
SURVEY = (100, 0, 120)  # stylus tip [mm], pointing down

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "rings")
os.makedirs(OUT_DIR, exist_ok=True)
POSES = os.path.join(OUT_DIR, "poses.csv")

print("""
=== Ring photos ===  (click in the image window first, so it gets the key presses)
 SPACE  save a photo      Q  quit
Tip: vary ring positions, rotations, the ring mix and the lighting between photos;
include all ring types, rings near the image edges, and a few empty / one-ring scenes.
""")

robot = MyRobot()
q = robot.move_c(*SURVEY, pitch_deg=-90)  # measured angles [deg]
cap = vision.open_camera()
vision.grab(cap)

new_file = not os.path.exists(POSES)
with open(POSES, "a", newline="") as f:
    log = csv.writer(f)
    if new_file:
        log.writerow(["image", "q1_deg", "q2_deg", "q3_deg", "q4_deg"])
    n = 0
    while True:
        ok, img = cap.read()
        if not ok:
            print("camera read failed")
            break
        view = img.copy()
        cv2.putText(view, f"saved: {n} | SPACE save | Q quit", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("rings", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            name = time.strftime("%Y%m%d_%H%M%S") + f"_{n:03d}.png"
            cv2.imwrite(os.path.join(OUT_DIR, name), img)
            log.writerow([name] + [f"{a:.2f}" for a in q])
            f.flush()
            n += 1
            print("saved", name)
        elif key == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
robot.home()
robot.close()
print(f"{n} photos in {OUT_DIR}")
