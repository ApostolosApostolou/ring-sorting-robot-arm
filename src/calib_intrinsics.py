# Camera calibration with a checkerboard -> calib/camera_intrinsics.npz
#   python calib_intrinsics.py          capture images, then calibrate
#   python calib_intrinsics.py images   calibrate from calib/intrinsics_images/
import os
import sys
import glob
import time
import numpy as np
import cv2

import vision

# Printed board
BOARD = (8, 6)       # inner corners (columns, rows)
SQUARE_MM = 30.0     # square size [mm]
MIN_IMAGES = 15      # images needed before calibrating

IMG_DIR = os.path.join(os.path.dirname(vision.INTRINSICS_FILE), "intrinsics_images")

# board corners in the board frame [mm]
OBJP = np.zeros((BOARD[0] * BOARD[1], 3), np.float32)
OBJP[:, :2] = np.mgrid[0:BOARD[0], 0:BOARD[1]].T.reshape(-1, 2) * SQUARE_MM
SUBPIX = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)  # corner refinement

HELP = f"""
=== Camera intrinsics calibration ===
Board: {BOARD[0]}x{BOARD[1]} inner corners, {SQUARE_MM} mm squares (edit at the top of this file if wrong).
 1. Glue the print on flat cardboard. Camera settings must be the ones you will use
    (resolution {vision.P.FRAME_W}x{vision.P.FRAME_H}, autofocus off).
 2. Hold the board 10-20 cm from the camera. When the corners are drawn in colour, press SPACE.
 3. Take {MIN_IMAGES}-25 images: move the board over the WHOLE image (also the corners and edges),
    and tilt it (left/right/up/down, up to ~45 deg). The dots show where you already have corners.
    Avoid motion blur: hold still when pressing SPACE.
 4. Press C to calibrate (Q quits without calibrating).
"""


def find_corners(gray, fast=False):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    if fast:
        flags += cv2.CALIB_CB_FAST_CHECK  # faster in the live view
    found, corners = cv2.findChessboardCorners(gray, BOARD, flags=flags)
    if found:
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), SUBPIX)
    return found, corners


def calibrate(img_pts, size, names):
    obj_pts = [OBJP] * len(img_pts)
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)

    # reprojection error per image [px]
    errs = []
    for i in range(len(img_pts)):
        proj, _ = cv2.projectPoints(OBJP, rvecs[i], tvecs[i], K, dist)
        diff = proj.reshape(-1, 2) - img_pts[i].reshape(-1, 2)
        errs.append(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))

    np.set_printoptions(precision=3, suppress=True)
    print(f"\nRMS reprojection error: {rms:.3f} px  (< 0.5 good, > 1 redo)")
    print("K =\n", K)
    print("distortion (k1 k2 p1 p2 k3) =", dist.ravel())
    print(f"fx, fy = {K[0, 0]:.1f}, {K[1, 1]:.1f} px   principal point = ({K[0, 2]:.1f}, {K[1, 2]:.1f}) px"
          f"   (image centre = ({size[0] / 2:.0f}, {size[1] / 2:.0f}))")
    worst = np.argsort(errs)[::-1][:3]
    print("worst images:", ", ".join(f"{names[i]} ({errs[i]:.2f} px)" for i in worst))
    if rms > 1.0:
        print("WARNING: error > 1 px. Delete the worst images in", IMG_DIR, "and run: python calib_intrinsics.py images")

    os.makedirs(os.path.dirname(vision.INTRINSICS_FILE), exist_ok=True)
    np.savez(vision.INTRINSICS_FILE, K=K, dist=dist, size=np.array(size), rms=rms,
             board=np.array(BOARD), square_mm=SQUARE_MM)
    print("saved", vision.INTRINSICS_FILE)


def from_images():
    # calibrate from the saved images
    names = sorted(glob.glob(os.path.join(IMG_DIR, "*.png")))
    img_pts, used, size = [], [], None
    for f in names:
        gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        size = gray.shape[::-1]
        found, corners = find_corners(gray)
        if found:
            img_pts.append(corners)
            used.append(os.path.basename(f))
        else:
            print("no board found in", os.path.basename(f), "-> skipped")
    if len(img_pts) < MIN_IMAGES:
        sys.exit(f"only {len(img_pts)} usable images, need {MIN_IMAGES}")
    calibrate(img_pts, size, used)


def live():
    print(HELP)
    os.makedirs(IMG_DIR, exist_ok=True)
    cap = vision.open_camera()
    img_pts, names = [], []
    session = time.strftime("%Y%m%d_%H%M%S")
    while True:
        ok, img = cap.read()
        if not ok:
            sys.exit("camera read failed")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found, corners = find_corners(gray, fast=True)

        view = img.copy()
        for pts in img_pts:  # corners of the saved images
            for x, y in pts.reshape(-1, 2):
                cv2.circle(view, (int(x), int(y)), 2, (255, 0, 0), -1)
        if found:
            cv2.drawChessboardCorners(view, BOARD, corners, found)
        status = "board FOUND - SPACE to save" if found else "no board"
        cv2.putText(view, f"{len(img_pts)}/{MIN_IMAGES} images | {status} | C calibrate | Q quit",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0) if found else (0, 0, 255), 2)
        cv2.imshow("calibration", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            if found:
                name = f"{session}_{len(img_pts):02d}.png"
                cv2.imwrite(os.path.join(IMG_DIR, name), img)
                img_pts.append(corners)
                names.append(name)
                print(f"saved image {len(img_pts)}")
            else:
                print("board not found, not saved")
        elif key == ord("c"):
            if len(img_pts) < MIN_IMAGES:
                print(f"need at least {MIN_IMAGES} images, have {len(img_pts)}")
                continue
            size = gray.shape[::-1]
            if size != (vision.P.FRAME_W, vision.P.FRAME_H):
                print(f"NOTE: camera gives {size}, robot_params says {(vision.P.FRAME_W, vision.P.FRAME_H)}"
                      " -> set FRAME_W/FRAME_H to the real size")
            calibrate(img_pts, size, names)
            break
        elif key == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    from_images() if len(sys.argv) > 1 and sys.argv[1] == "images" else live()
