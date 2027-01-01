# Ring detection and inspection: centre [mm], outer/inner diameter, crack, verdict good/wrong_size/cracked
#   python detect_rings.py                          live view from the survey pose
#   python detect_rings.py data/rings/<photo>.png   on a saved photo
import os
import sys
import csv
import numpy as np
import cv2

import robot_params as P
import vision

# Settings
SURVEY = (100, 0, 120)  # stylus tip [mm] for the live view
OD_GOOD = 40.0          # outer diameter of a good ring [mm]
OD_TOL = 2.0            # tolerance on the outer diameter [mm]
THRESH_SCALE = 0.85     # threshold = THRESH_SCALE * Otsu
MIN_AREA_PX = 3000      # ignore smaller blobs [px]
MIN_FILL = 0.85         # blob area / circle area, lower = not a ring
CRACK_BRIGHT = 25       # bright crack = narrow wedge this much brighter than its neighbours [grey levels]
CRACK_DARK = 0.4        # dark crack (in shadow) = narrow wedge this fraction darker than its neighbours [0..1]
CRACK_SIDE_DEG = 10     # neighbours this many degrees to both sides

Z_PLANE = P.Z_TABLE + P.RING_HEIGHT  # ring tops [mm]


def fit_circle(xy):
    # least-squares circle fit (Kasa), second pass without outliers
    for _ in range(2):
        A = np.column_stack([xy[:, 0], xy[:, 1], np.ones(len(xy))])
        D, E, F = np.linalg.lstsq(A, -(xy ** 2).sum(axis=1), rcond=None)[0]
        c = np.array([-D / 2, -E / 2])
        r = np.sqrt(c @ c - F)
        res = np.abs(np.linalg.norm(xy - c, axis=1) - r)
        xy = xy[res < 3 * np.median(res) + 1e-9]
    return c, r


def angular_profile(gray, c, r_in, r_out, n=360):
    # grey values along 12 radii across the ring, for n angles
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rs = np.linspace(r_in + 0.15 * (r_out - r_in), r_out - 0.15 * (r_out - r_in), 12)
    X = (c[0] + np.outer(np.cos(th), rs)).astype(np.float32)
    Y = (c[1] + np.outer(np.sin(th), rs)).astype(np.float32)
    return cv2.remap(gray.astype(np.float32), X, Y, cv2.INTER_LINEAR)


def find_crack(gray, c, r_in, r_out):
    # crack = bright or dark across the ring at one angle but not at the neighbours; angle [deg] or None
    v = angular_profile(gray, c, r_in, r_out)
    bright = np.percentile(v, 20, axis=1)  # high if most of the radial line is bright
    dark = np.percentile(v, 80, axis=1)    # low if most of the radial line is dark
    s = CRACK_SIDE_DEG
    score_b = bright - np.maximum(np.roll(bright, s), np.roll(bright, -s))
    side = np.minimum(np.roll(dark, s), np.roll(dark, -s))
    score_d = (side - dark) / np.maximum(side, 1)  # relative: the rings are already dark, so a shadow is only a few levels darker
    score = np.maximum(score_b / CRACK_BRIGHT, score_d / CRACK_DARK)  # > 1 = crack
    return int(np.argmax(score)) if score.max() > 1 else None


def detect(img, q_deg, K, dist):
    # all rings in the image (taken at joint angles q_deg), nearest to the image centre first
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    otsu, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, mask = cv2.threshold(blur, THRESH_SCALE * otsu, 255, cv2.THRESH_BINARY_INV)  # rings = white
    contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    h, w = gray.shape

    rings = []
    for i, cnt in enumerate(contours):
        if hier[0][i][3] != -1 or cv2.contourArea(cnt) < MIN_AREA_PX:
            continue  # hole or small blob
        pts = cnt.reshape(-1, 2).astype(float)
        if pts[:, 0].min() < 2 or pts[:, 1].min() < 2 or pts[:, 0].max() > w - 3 or pts[:, 1].max() > h - 3:
            continue  # touches the image border
        (cx, cy), R_px = cv2.minEnclosingCircle(cnt)
        if cv2.contourArea(cv2.convexHull(cnt)) / (np.pi * R_px ** 2) < MIN_FILL:
            continue  # not round

        # outer edge points, and hole points (largest inner contour, or inner points if the hole is open)
        d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
        outer_px = pts[d > 0.85 * R_px]
        holes = [contours[j] for j in range(len(contours))
                 if hier[0][j][3] == i and cv2.contourArea(contours[j]) > np.pi * (0.2 * R_px) ** 2]
        inner_px = max(holes, key=cv2.contourArea).reshape(-1, 2).astype(float) if holes else pts[d < 0.7 * R_px]
        if len(inner_px) < 10:
            continue  # no hole

        # circles in the image [px] and on the ring-top plane [mm]
        c_out_px, r_out_px = fit_circle(outer_px)
        c_in_px, r_in_px = fit_circle(inner_px)
        c_out, r_out = fit_circle(vision.pixels_to_base(outer_px, q_deg, Z_PLANE, K, dist)[:, :2])
        c_in, r_in = fit_circle(vision.pixels_to_base(inner_px, q_deg, Z_PLANE, K, dist)[:, :2])

        c_px = (c_out_px + c_in_px) / 2
        crack = find_crack(gray, c_px, r_in_px, r_out_px)
        od = 2 * r_out
        verdict = "cracked" if crack is not None else ("wrong_size" if abs(od - OD_GOOD) > OD_TOL else "good")
        rings.append({
            # centre = mean of the outer and hole circles (their perspective shifts cancel)
            "center": np.array([*(c_out + c_in) / 2, Z_PLANE]),  # [mm], base frame
            "od": od, "id": 2 * r_in,                             # outer / inner diameter [mm]
            "cracked": crack is not None, "verdict": verdict,
            "center_px": c_px, "r_out_px": r_out_px, "r_in_px": r_in_px, "crack_deg": crack,
        })
    cx0, cy0 = K[0, 2], K[1, 2]  # principal point
    return sorted(rings, key=lambda r: np.hypot(r["center_px"][0] - cx0, r["center_px"][1] - cy0))


COLOURS = {"good": (0, 200, 0), "wrong_size": (0, 165, 255), "cracked": (0, 0, 255)}  # BGR


def draw(img, rings):
    view = img.copy()
    for k, r in enumerate(rings):
        col = COLOURS[r["verdict"]]
        c = tuple(int(v) for v in r["center_px"])
        cv2.circle(view, c, int(r["r_out_px"]), col, 2)
        cv2.circle(view, c, int(r["r_in_px"]), col, 1)
        cv2.drawMarker(view, c, col, cv2.MARKER_CROSS, 12, 2)
        if r["crack_deg"] is not None:  # mark the crack
            a = np.radians(r["crack_deg"])
            p1 = (int(c[0] + r["r_in_px"] * np.cos(a)), int(c[1] + r["r_in_px"] * np.sin(a)))
            p2 = (int(c[0] + r["r_out_px"] * np.cos(a)), int(c[1] + r["r_out_px"] * np.sin(a)))
            cv2.line(view, p1, p2, col, 3)
        txt = f"{k}: {r['verdict']} OD {r['od']:.1f}"
        cv2.putText(view, txt, (c[0] - 60, c[1] - int(r["r_out_px"]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    return view


def report(rings):
    if not rings:
        print("no rings")
    for k, r in enumerate(rings):
        x, y, z = r["center"]
        print(f"{k}: {r['verdict']:10s} centre ({x:6.1f}, {y:6.1f}, {z:5.1f}) mm   OD {r['od']:5.1f} mm   ID {r['id']:5.1f} mm")


def q_from_csv(path):
    # joint angles [deg] of a saved photo (poses.csv)
    with open(os.path.join(os.path.dirname(path), "poses.csv")) as f:
        for row in csv.DictReader(f):
            if row["image"] == os.path.basename(path):
                return np.array([float(row[f"q{i}_deg"]) for i in range(1, 5)])
    raise KeyError(f"{os.path.basename(path)} not in poses.csv")


if __name__ == "__main__":
    K, dist, _ = vision.load_intrinsics()

    if len(sys.argv) > 1:  # saved photos
        for path in sys.argv[1:]:
            img = cv2.imread(path)
            rings = detect(img, q_from_csv(path), K, dist)
            print(f"\n{path}")
            report(rings)
            cv2.imshow("rings", draw(img, rings))
            print("press any key in the image window for the next photo")
            cv2.waitKey(0)
        sys.exit()

    from MyRobot import MyRobot  # live view
    robot = MyRobot()
    q = robot.move_c(*SURVEY, pitch_deg=-90)
    cap = vision.open_camera()
    vision.grab(cap)
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "detections")
    print("SPACE = print results   S = save annotated image   Q = quit   (click the image window first)")
    n = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        rings = detect(img, q, K, dist)
        view = draw(img, rings)
        cv2.imshow("rings", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            report(rings)
        elif key == ord("s"):
            os.makedirs(out_dir, exist_ok=True)
            cv2.imwrite(os.path.join(out_dir, f"detection_{n:03d}.png"), view)
            print("saved", f"detection_{n:03d}.png")
            n += 1
        elif key == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    robot.home()
    robot.close()
