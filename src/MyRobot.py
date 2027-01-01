# Robot driver: joint moves (DH angles, deg) and Cartesian moves (stylus tip, mm)
import time
import numpy as np

import robot_params as P
import kinematics as kin
import dxl

DEG_PER_TICK = 300 / 1023  # AX-12A: 1024 ticks over 300 deg


class MyRobot:
    def __init__(self, home=True):
        self.bus = dxl.Bus(P.DEVICENAME, P.BAUDRATE)
        self.ids = P.MOTOR_IDS
        self.q_cmd = None  # last commanded angles [deg]
        self.set_speed(P.SPEED)
        self.set_torque_limit(P.TORQUE)
        self.set_compliance(P.COMPLIANCE_MARGIN, P.COMPLIANCE_SLOPE)
        self.enable_motors()
        if home:
            self.home()

    @staticmethod
    def deg_to_ticks(q_deg):
        # DH angles [deg] -> ticks, clamped to the servo range
        motor_deg = P.JOINT_SIGNS * np.asarray(q_deg) + P.JOINT_OFFSETS_DEG
        return np.clip(np.round(motor_deg / DEG_PER_TICK), 0, 1023).astype(int)

    @staticmethod
    def ticks_to_deg(ticks):
        # present ticks -> DH angles [deg]
        return P.JOINT_SIGNS * (np.asarray(ticks) * DEG_PER_TICK - P.JOINT_OFFSETS_DEG)

    @staticmethod
    def check_limits(q_deg):
        for i, (q, (lo, hi)) in enumerate(zip(q_deg, P.JOINT_LIMITS_DEG)):
            if not lo <= q <= hi:
                raise ValueError(f"joint {i+1} = {q:.1f} deg outside limits [{lo}, {hi}] deg")

    def set_speed(self, speed):
        # fraction of max speed (0, 1]
        speed = np.broadcast_to(speed, (4,))
        if np.any((speed <= 0) | (speed > 1)):
            raise ValueError("speed must be in (0, 1]")  # 0 = max speed on the AX-12A
        for dxl_id, s in zip(self.ids, speed):
            self.bus.write2(dxl_id, dxl.MOVING_SPEED, max(1, round(s * 1023)))

    def set_torque_limit(self, torque):
        # fraction of max torque (0, 1]
        torque = np.broadcast_to(torque, (4,))
        if np.any((torque <= 0) | (torque > 1)):
            raise ValueError("torque must be in (0, 1]")
        for dxl_id, t in zip(self.ids, torque):
            self.bus.write2(dxl_id, dxl.TORQUE_LIMIT, round(t * 1023))

    def set_compliance(self, margin, slope):
        # servo position loop: dead band [ticks] and slope (lower = stiffer)
        for dxl_id in self.ids:
            self.bus.write1(dxl_id, dxl.CW_COMPLIANCE_MARGIN, margin)
            self.bus.write1(dxl_id, dxl.CCW_COMPLIANCE_MARGIN, margin)
            self.bus.write1(dxl_id, dxl.CW_COMPLIANCE_SLOPE, slope)
            self.bus.write1(dxl_id, dxl.CCW_COMPLIANCE_SLOPE, slope)

    def enable_motors(self):
        # goal = present position first, so the arm does not jump
        ticks = [self.bus.read2(dxl_id, dxl.PRESENT_POSITION) for dxl_id in self.ids]
        self.bus.sync_write2(dxl.GOAL_POSITION, self.ids, ticks)
        for dxl_id in self.ids:
            self.bus.write1(dxl_id, dxl.TORQUE_ENABLE, 1)

    def disable_motors(self):
        # torque off (hold the arm)
        for dxl_id in self.ids:
            self.bus.write1(dxl_id, dxl.TORQUE_ENABLE, 0)

    def close(self):
        # torque stays on
        self.bus.close()

    def read_joint_angles(self):
        # measured DH angles [deg]
        return self.ticks_to_deg([self.bus.read2(dxl_id, dxl.PRESENT_POSITION) for dxl_id in self.ids])

    def read_ee_position(self):
        # measured stylus tip [mm] (FK of the measured angles)
        return kin.fk(np.radians(self.read_joint_angles()))[:3, 3]

    def move_j(self, q1, q2, q3, q4, wait=True, tol_deg=2.0, settle_s=0.3, timeout_s=10.0):
        # move to DH angles [deg]; wait=True waits until the arm stops and returns the measured angles
        q_des = np.array([q1, q2, q3, q4], dtype=float)
        self.check_limits(q_des)
        self.bus.sync_write2(dxl.GOAL_POSITION, self.ids, self.deg_to_ticks(q_des))
        self.q_cmd = q_des
        if not wait:
            return None

        # settled = no joint moved more than ~1 tick during settle_s
        t0 = time.time()
        ref, t_ref = None, t0
        while time.time() - t0 < timeout_s:
            time.sleep(0.05)
            try:
                q = self.read_joint_angles()
            except IOError:
                continue
            if ref is None or np.any(np.abs(q - ref) > 1.5 * DEG_PER_TICK):
                ref, t_ref = q, time.time()  # still moving
            elif time.time() - t_ref >= settle_s:
                break
        else:
            print(f"move_j: timeout after {timeout_s} s")

        q = self.read_joint_angles()
        if np.any(np.abs(q - q_des) > tol_deg):
            print(f"move_j: settled with error {np.round(q - q_des, 2)} deg (measured - commanded)")
        return q

    def move_c(self, x, y, z, pitch_deg=-90, **kwargs):
        # stylus tip to (x, y, z) [mm], pitch -90 = pointing down
        q = np.degrees(kin.ik(x, y, z, np.radians(pitch_deg)))
        return self.move_j(*q, **kwargs)

    def move_line(self, x, y, z, pitch_deg=-90, speed=20.0, rate_hz=20.0):
        # straight line from the last commanded point to (x, y, z) [mm], peak speed [mm/s]
        q0 = self.q_cmd if self.q_cmd is not None else self.read_joint_angles()
        p0 = kin.fk(np.radians(q0))[:3, 3]  # start point
        p1 = np.array([x, y, z], dtype=float)
        L = np.linalg.norm(p1 - p0)
        if L < 0.5:
            return np.array([self.read_ee_position()])

        # quintic time scaling s = 10 tau^3 - 15 tau^4 + 6 tau^5, peak speed 1.875 L / T
        T = 1.875 * L / speed
        n = max(2, int(np.ceil(T * rate_hz)))
        tau = np.arange(1, n + 1) / n
        s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5

        # waypoints on the line -> IK, all checked before moving
        path = [np.degrees(kin.ik(*(p0 + si * (p1 - p0)), np.radians(pitch_deg))) for si in s]
        for q in path:
            self.check_limits(q)

        # stream the set-points at rate_hz
        measured = []
        t0 = time.perf_counter()
        for k, q in enumerate(path):
            self.move_j(*q, wait=False)
            measured.append(self.read_ee_position())
            delay = t0 + (k + 1) / rate_hz - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
        self.move_j(*path[-1])  # settle at the end point
        measured.append(self.read_ee_position())
        return np.array(measured)

    def home(self, **kwargs):
        return self.move_j(*P.HOME_DEG, **kwargs)
