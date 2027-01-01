# Camera helpers: open the camera, grab frames, pixel <-> base frame
# Camera frame c (OpenCV): z_c along the optical axis, x_c right, y_c down in the image
import os
import sys
import numpy as np
import cv2

import robot_params as P
import kinematics as kin

INTRINSICS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib", "camera_intrinsics.npz")


def open_camera():
    backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY  # other systems: OpenCV chooses
    cap = cv2.VideoCapture(P.CAMERA_INDEX, backend)
    if not cap.isOpened():
        raise IOError(f"cannot open camera {P.CAMERA_INDEX} (try another CAMERA_INDEX in robot_params.py)")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, P.FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, P.FRAME_H)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep only the newest frame
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)   # fixed focus
    return cap


def grab(cap, flush=5):
    # drop old buffered frames and return a fresh one
    for _ in range(flush):
        cap.grab()
    ok, img = cap.read()
    if not ok:
        raise IOError("camera read failed")
    return img


def load_intrinsics():
    # K and distortion coefficients from calib_intrinsics.py
    if not os.path.exists(INTRINSICS_FILE):
        raise FileNotFoundError(f"{INTRINSICS_FILE} missing -> run calib_intrinsics.py first")
    d = np.load(INTRINSICS_FILE)
    return d["K"], d["dist"], tuple(d["size"])  # size = (width, height)


def R5c():
    # rotation frame 5 -> camera frame c (camera looks along the stylus: z_c = x_5)
    R0 = np.array([[0, 0, 1],
                   [1, 0, 0],
                   [0, 1, 0]], dtype=float)  # roll 0: x_c = y_5, y_c = z_5
    a = np.radians(P.CAM_ROLL_DEG)
    Rz = np.array([[np.cos(a), -np.sin(a), 0],
                   [np.sin(a),  np.cos(a), 0],
                   [0, 0, 1]])
    return R0 @ Rz


def camera_pose(q_deg):
    # T0c = T04(q) T45 T5c, q = measured angles [deg]
    T5c = np.eye(4)
    T5c[:3, :3] = R5c()
    return kin.fk(np.radians(q_deg)) @ P.T45 @ T5c


def pixels_to_base(uv, q_deg, z_plane, K, dist):
    # pixels (N x 2) -> points (N x 3) [mm] where their rays hit the plane z = z_plane
    n = cv2.undistortPoints(np.asarray(uv, dtype=float).reshape(-1, 1, 2), K, dist).reshape(-1, 2)  # normalised
    T = camera_pose(q_deg)
    R, o = T[:3, :3], T[:3, 3]                       # camera orientation and centre
    d = np.column_stack([n, np.ones(len(n))]) @ R.T  # ray directions
    with np.errstate(divide="ignore"):
        t = (z_plane - o[2]) / d[:, 2]
    if np.any(~(t > 0)):
        raise ValueError("a pixel's ray does not hit the plane in front of the camera")
    return o + t[:, None] * d


def pixel_to_base(u, v, q_deg, z_plane, K, dist):
    # single pixel -> point [mm] on the plane z = z_plane
    return pixels_to_base([[u, v]], q_deg, z_plane, K, dist)[0]


def base_to_pixel(p, q_deg, K, dist):
    # point p [mm] in the base frame -> pixel (u, v)
    T = camera_pose(q_deg)
    R, o = T[:3, :3], T[:3, 3]
    pc = R.T @ (np.asarray(p, dtype=float) - o)  # camera frame
    uv, _ = cv2.projectPoints(pc.reshape(1, 3), np.zeros(3), np.zeros(3), K, dist)
    return uv.ravel()
