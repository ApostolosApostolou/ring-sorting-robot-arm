# Forward and inverse kinematics of the stylus (frame 4). Angles in rad, lengths in mm.
import numpy as np
from robot_params import D1, A2, A3, A4


def fk(q):
    # DH angles q -> T04
    c1, s1 = np.cos(q[0]), np.sin(q[0])
    q2, q23, q234 = q[1], q[1] + q[2], q[1] + q[2] + q[3]  # q234 = stylus pitch
    r = A2*np.cos(q2) + A3*np.cos(q23) + A4*np.cos(q234)        # horizontal reach
    z = D1 + A2*np.sin(q2) + A3*np.sin(q23) + A4*np.sin(q234)   # height
    c, s = np.cos(q234), np.sin(q234)
    return np.array([[c*c1, -s*c1,  s1, r*c1],
                     [c*s1, -s*s1, -c1, r*s1],
                     [s,     c,    0.0, z],
                     [0.0,   0.0,  0.0, 1.0]])


def ik(x, y, z, pitch):
    # tip (x, y, z) and stylus pitch (-pi/2 = pointing down) -> q, elbow-up
    q1 = np.arctan2(y, x)
    r = np.hypot(x, y)
    s = z - D1
    r3 = r - A4*np.cos(pitch)  # wrist point
    s3 = s - A4*np.sin(pitch)
    D = (r3**2 + s3**2 - A2**2 - A3**2) / (2*A2*A3)  # cos(q3)
    if abs(D) > 1:
        raise ValueError(f"point ({x:.0f}, {y:.0f}, {z:.0f}) mm out of reach")
    q3 = np.arctan2(-np.sqrt(1 - D**2), D)  # elbow-up: q3 < 0
    q2 = np.arctan2(s3, r3) - np.arctan2(A3*np.sin(q3), A2 + A3*np.cos(q3))
    q4 = pitch - q2 - q3
    q = np.array([q1, q2, q3, q4])
    return np.arctan2(np.sin(q), np.cos(q))  # wrap to (-pi, pi]

