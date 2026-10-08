#!/usr/bin/env python3
"""Fixed 20-point EE benchmark: offline IK/FK by default, explicit guarded live run.

The workspace is an IK-tested rectangular subset, not the entire nonconvex
workspace and not a collision certificate. Encoder FK is not external metrology.
No inference, camera or SSH is used. Gripper stays at its measured raw position.
"""
from __future__ import annotations

import argparse
import csv
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import select
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from config.runtime_config import load_runtime_config
from control.bp_delta_controller import BPDeltaController
from control.effector_geometry import EffectorGeometry
from control.gravity_compensation import GravityCompensator
from control.joint_mapping import JointMapping
from control.motor_io import MotorIO, ARM_JOINTS, ALL_MOTORS
from control.safety import SafetyError, require_joint_limits, require_raw_goal_ticks, finite_vector
from ik.ik_solver_v7 import DLSInverseKinematicsV7

ROOT = Path(__file__).resolve().parent
DEFAULT_TARGETS = ROOT / "evaluation/ee20_targets_90.json"
CENTRE_Q_DEG = np.array([0.0, -45.0, 55.0, -20.0, 0.0])
SEED = 20261007
POSITION_TOL_M = 1e-4
ROTATION_TOL_RAD = 5e-4
JOINT_RESERVE_DEG = 6.0  # Existing max gravity bias (3.429deg) + P correction (2deg).
RECOVERY_MAX_OUTSIDE_TICKS = 64
RECOVERY_INSET_TICKS = 16
RECOVERY_JITTER_TICKS = 8
RECOVERY_TIMEOUT_S = 3.0


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summary(values):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return {"count":0,"mean":None,"p95":None,"max":None}
    return {"count": len(a), "mean": float(a.mean()), "p95": float(np.percentile(a, 95)), "max": float(a.max())}


def context():
    cfg = load_runtime_config()
    ik = DLSInverseKinematicsV7(str(cfg.gravity_urdf), limit_margin_ratio=0.90)
    gravity = GravityCompensator.from_runtime_config(cfg)
    mapping = JointMapping(cfg.motor_mapping_path, cfg.motor_calibration)
    geometry = EffectorGeometry(cfg.gravity_urdf)
    return cfg, ik, gravity, mapping, geometry


def fingerprints(cfg):
    return {"urdf": digest(cfg.gravity_urdf), "calibration": digest(cfg.motor_calibration),
            "motor_mapping": digest(cfg.motor_mapping_path), "payload": digest(cfg.payload_model_path)}


def pose_error(target, actual):
    d = actual[:3, 3] - target[:3, 3]
    rotation = Rotation.from_matrix(target[:3, :3] @ actual[:3, :3].T).as_rotvec()
    return d, float(np.linalg.norm(d)), float(np.linalg.norm(rotation[:2]))


def independent_fk(geometry, ik, q):
    return geometry.forward(dict(zip(ik.joint_names, q)))["tcp_link"]


def solve(ik, position, rotation, seed):
    q = ik.solve(np.asarray(position), np.asarray(rotation), np.asarray(seed), max_iter=250,
                 pos_tol=POSITION_TOL_M, rot_tol=ROTATION_TOL_RAD)
    require_joint_limits(q, ik.joint_names, ik.safe_limits)
    if not ik.last_converged or ik.last_position_error > POSITION_TOL_M or ik.last_orientation_error > ROTATION_TOL_RAD:
        raise SafetyError(f"IK failure: {ik.last_position_error*1000:.3f}mm, {np.rad2deg(ik.last_orientation_error):.3f}deg")
    return q


def nominal_reserve(ik, q):
    margin = np.deg2rad(JOINT_RESERVE_DEG)
    return all(lo+margin <= q[i] <= hi-margin for i, (lo, hi) in enumerate(ik.safe_limits.values()))


def move_duration(q_from_deg, q_to_deg, requested_seconds, max_speed_deg_s):
    """Quintic peak speed is 1.875*delta/duration; never defeat the speed cap."""
    difference = float(np.max(np.abs(np.asarray(q_to_deg)-np.asarray(q_from_deg))))
    return max(float(requested_seconds), 1.875*difference/float(max_speed_deg_s))


def validate_measurement_policy(policy):
    """Opt-in settled scoring; the ordinary fixed 3s benchmark stays unchanged."""
    if not isinstance(policy,dict):raise SafetyError("Measurement policy must be a mapping")
    mode=policy.get("mode","fixed")
    if mode not in {"fixed","settled"}:raise SafetyError("Unknown measurement mode")
    bounds={"arrival_tolerance_deg":(.1,5.),"steady_window_s":(.25,2.),
            "center_drift_deg":(.05,.5),"measure_seconds":(.5,3.)}
    defaults={"arrival_tolerance_deg":5.,"steady_window_s":.5,"center_drift_deg":.25,"measure_seconds":1.}
    if set(policy)-({"mode"}|set(bounds)):raise SafetyError("Unknown measurement setting")
    result={"mode":mode}
    for name,(lo,hi) in bounds.items():
        value=policy.get(name,defaults[name])
        if isinstance(value,bool) or not np.isfinite(value) or not lo<=value<=hi:
            raise SafetyError(f"{name} must be finite {lo}..{hi}")
        result[name]=float(value)
    return result


def settled_arrived(samples,q_goal,policy):
    """Require near-goal pose AND a stable centre, not just passage through it.

    Comparing averages at both ends rejects constant slow travel; short-period
    oscillation is subsequently included in the hold jitter score, not hidden.
    """
    if not samples:return False
    end=samples[-1]["elapsed_s"]
    window=[r for r in samples if r["elapsed_s"]>=end-policy["steady_window_s"]]
    if len(window)<5 or end-window[0]["elapsed_s"]<policy["steady_window_s"]-.05:return False
    actual=np.array([[r[f"actual_{n}_deg"] for n in ARM_JOINTS] for r in window])
    if np.max(np.abs(actual-np.asarray(q_goal)))>policy["arrival_tolerance_deg"]:return False
    count=max(1,len(window)//4)
    drift=np.max(np.abs(actual[-count:].mean(axis=0)-actual[:count].mean(axis=0)))
    return bool(drift<=policy["center_drift_deg"])


def single_target(cfg, ik, xyz_mm, current_q_deg, rotation=None):
    """Offline IK with 90%/6deg target bounds; preserve measured orientation.

    Execution may use 98% diagnostic bounds: temporarily use the same 90%
    planning contract as the fixed grid, then restore execution settings.
    """
    position = finite_vector(xyz_mm, 3, "target XYZ millimetres")/1000
    seed = np.deg2rad(finite_vector(current_q_deg, 5, "current arm angles"))
    orientation = ik.forward_kinematics(seed)[:3, :3] if rotation is None else np.asarray(rotation)
    previous_limits = ik.safe_limits
    ik.safe_limits = {name: ((lo+hi)/2-(hi-lo)*.45, (lo+hi)/2+(hi-lo)*.45)
                      for name, (lo, hi) in ik.PHYSICAL_JOINT_LIMITS_RAD.items()}
    try:
        q = solve(ik, position, orientation, seed)
        if not nominal_reserve(ik, q):
            raise SafetyError("Direct target violates the 6deg actuator reserve")
        actual = ik.forward_kinematics(q)
        geometry = EffectorGeometry(cfg.gravity_urdf)
        if not np.allclose(actual, independent_fk(geometry, ik, q), atol=1e-10, rtol=0):
            raise SafetyError("Independent FK disagrees for direct target")
    finally:
        ik.safe_limits = previous_limits
    return {"id": 1, "xyz_m": position.tolist(), "rotation_matrix": orientation.tolist(),
            "ik_reference_q_rad": q.tolist(), "ik_fk_error_mm":float(np.linalg.norm(actual[:3,3]-position)*1000)}


def grid_positions(centre, half_span, shape):
    axes = [np.linspace(-1, 1, size) for size in shape]
    return [centre + np.asarray(offset)*half_span for offset in itertools.product(*axes)]


def generate_targets(cfg, ik, gravity, geometry):
    centre_q = np.deg2rad(CENTRE_Q_DEG)
    centre_pose = ik.forward_kinematics(centre_q)
    # A reproducible conservative front/above-table test box. Shrink if any
    # of the 45 outer-grid samples cannot satisfy orientation/limits/reserve.
    initial_half_span = np.array([0.065, 0.140, 0.090])
    attempts = []
    outer_half_span = None
    for scale in np.arange(1.0, 0.19, -0.1):
        candidate = initial_half_span * scale
        valid = 0
        for position in grid_positions(centre_pose[:3, 3], candidate, (5, 3, 3)):
            if position[0] < 0.12 or position[2] < 0.10:
                break
            try:
                q = solve(ik, position, centre_pose[:3, :3], centre_q)
                if not nominal_reserve(ik, q):
                    break
                supported = np.rad2deg(q)+gravity.support_bias_deg(q)
                require_joint_limits(np.deg2rad(supported), ik.joint_names, ik.safe_limits)
                valid += 1
            except SafetyError:
                break
        attempts.append({"scale": float(scale), "valid_outer_samples_before_first_failure": valid})
        if valid == 45:
            outer_half_span = candidate
            break
    if outer_half_span is None:
        raise SafetyError("No tested reachable box; refuse to invent unreachable targets")
    inner_half_span = outer_half_span * 0.90
    targets = []
    for index, p in enumerate(grid_positions(centre_pose[:3, 3], inner_half_span, (5, 2, 2)), 1):
        q = solve(ik, p, centre_pose[:3, :3], centre_q)
        if not nominal_reserve(ik, q):
            raise SafetyError("Inner target lost actuator margin")
        fk = ik.forward_kinematics(q)
        independent = independent_fk(geometry, ik, q)
        if not np.allclose(fk, independent, atol=1e-10, rtol=0):
            raise SafetyError("Independent URDF FK and production FK disagree")
        targets.append({"id": index, "xyz_m": p.tolist(), "rotation_matrix": centre_pose[:3, :3].tolist(),
                        "ik_reference_q_rad": q.tolist(), "ik_fk_error_mm": float(np.linalg.norm(fk[:3, 3]-p)*1000)})
    return {"schema_version": 1, "fingerprints": fingerprints(cfg), "rng_seed": SEED,
            "definition": "20 fixed 5x2x2 Cartesian grid points inside 90% of a 45-sample IK-tested rectangular workspace subset; arm joint bounds separately shrunk to 90% with a 6deg nominal actuator reserve.",
            "centre_q_deg": CENTRE_Q_DEG.tolist(), "centre_xyz_m": centre_pose[:3, 3].tolist(),
            "outer_box_half_span_m": outer_half_span.tolist(), "inner_box_half_span_m": inner_half_span.tolist(),
            "outer_grid_attempts": attempts, "joint_limit_ratio": 0.90, "nominal_joint_reserve_deg": JOINT_RESERVE_DEG,
            "position_tolerance_m": POSITION_TOL_M, "rotation_xy_tolerance_rad": ROTATION_TOL_RAD,
            "collision_free_certified": False, "orientation": "Fixed target rotation; solver constrains base-frame rotation-error X/Y, yaw free",
            "gripper": "Never opened/closed; preserve measured raw, torque left disabled",
            "targets": targets}


def load_targets(path, cfg, ik):
    record = json.loads(Path(path).read_text())
    if record["fingerprints"] != fingerprints(cfg):
        raise SafetyError("URDF/mapping/calibration/payload changed: regenerate and validate the target file")
    if len(record["targets"]) != 20 or record["joint_limit_ratio"] != .90:
        raise SafetyError("Target count or 90% margin contract differs")
    expected_positions = grid_positions(np.array(record["centre_xyz_m"]), np.array(record["inner_box_half_span_m"]), (5,2,2))
    for target, expected in zip(record["targets"], expected_positions):
        if not np.allclose(target["xyz_m"], expected, atol=1e-12, rtol=0):
            raise SafetyError("Fixed Cartesian grid was modified")
        q = np.array(target["ik_reference_q_rad"])
        require_joint_limits(q, ik.joint_names, ik.safe_limits)
        if not nominal_reserve(ik, q):
            raise SafetyError("Target violates nominal actuator reserve")
        actual = ik.forward_kinematics(q)
        desired = np.eye(4);desired[:3,3]=target["xyz_m"];desired[:3,:3]=target["rotation_matrix"]
        _, p, r = pose_error(desired, actual)
        if p > POSITION_TOL_M or r > ROTATION_TOL_RAD:
            raise SafetyError("Stored reference solution does not reach target")
    return record


def validate_kinematics(cfg, ik, geometry, record, sample_count=500):
    rng = np.random.default_rng(SEED)
    bounds = np.array(list(ik.safe_limits.values()))
    margin = np.deg2rad(JOINT_RESERVE_DEG)
    q_samples = rng.uniform(bounds[:,0]+margin, bounds[:,1]-margin, (sample_count,5))
    results = {"exact": [], "perturbed": [], "grid20": []}
    failures = []
    cross_check = []
    for index, q_ref in enumerate(q_samples):
        desired = ik.forward_kinematics(q_ref)
        cross_check.append(float(np.max(np.abs(desired-independent_fk(geometry,ik,q_ref)))))
        for label, seed in [("exact",q_ref),("perturbed",q_ref+np.deg2rad(rng.uniform(-2,2,5)))]:
            try:
                q = solve(ik,desired[:3,3],desired[:3,:3],seed)
                _, p, r = pose_error(desired, ik.forward_kinematics(q))
                results[label].append({"position_mm": p*1000, "rotation_xy_deg": np.rad2deg(r)})
            except SafetyError as exc:
                failures.append({"test":label,"sample":index,"reason":str(exc)})
    for target in record["targets"]:
        q_ref = np.array(target["ik_reference_q_rad"])
        seed = q_ref + np.deg2rad(rng.uniform(-2,2,5))
        desired=np.eye(4);desired[:3,3]=target["xyz_m"];desired[:3,:3]=target["rotation_matrix"]
        try:
            q=solve(ik,desired[:3,3],desired[:3,:3],seed)
            _,p,r=pose_error(desired,ik.forward_kinematics(q))
            results["grid20"].append({"id":target["id"],"position_mm":p*1000,"rotation_xy_deg":np.rad2deg(r)})
        except SafetyError as exc:
            failures.append({"test":"grid20","id":target["id"],"reason":str(exc)})
    # Warm-started 300-step trajectory around the benchmark centre.
    q=np.deg2rad(CENTRE_Q_DEG);centre=ik.forward_kinematics(q);path_errors=[];jumps=[]
    for index,t in enumerate(np.linspace(0,2*np.pi,300)):
        p=centre[:3,3]+np.array([.008*np.sin(t),.008*np.sin(2*t),.008*np.sin(3*t)])
        rot=Rotation.from_rotvec([.02*np.sin(t),.02*np.cos(t),0]).as_matrix()@centre[:3,:3]
        try:
            new_q=solve(ik,p,rot,q);jumps.append(float(np.max(np.abs(np.rad2deg(new_q-q)))))
            path_errors.append(float(np.linalg.norm(ik.forward_kinematics(new_q)[:3,3]-p)*1000));q=new_q
        except SafetyError as exc:
            failures.append({"test":"smooth300","sample":index,"reason":str(exc)})
    stats={label:{"success_count":len(rows),"position_mm":summary([r["position_mm"] for r in rows]),
                  "rotation_xy_deg":summary([r["rotation_xy_deg"] for r in rows])} for label,rows in results.items() if rows}
    return {"status":"PASS" if not failures and max(cross_check)<1e-10 and max(jumps,default=0)<10 else "FAIL",
            "fingerprints":fingerprints(cfg),"tests":stats,"smooth300":{"success_count":len(path_errors),"position_mm":summary(path_errors),"max_joint_step_deg":max(jumps,default=0)},
            "independent_fk_max_matrix_difference":max(cross_check),"failures":failures,"grid_rows":results["grid20"],
            "hardware_access":0,"motor_writes":0,"physical_tracking_error":None,
            "note":"Numerical IK/FK consistency only. Real tracking requires execute; encoder-FK error is not independently measured physical TCP error."}


def draw_targets(record, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig=plt.figure(figsize=(8,7));ax=fig.add_subplot(111,projection="3d")
    points=np.array([t["xyz_m"] for t in record["targets"]])*1000
    ax.scatter(*points.T,c=points[:,2],cmap="viridis",s=50)
    for t,p in zip(record["targets"],points):ax.text(*p,str(t["id"]))
    title = "Direct EE XYZ goal: base frame" if len(points) == 1 else "Fixed 20 EE targets: 5 x 2 x 2, tested box inner 90%"
    ax.set(xlabel="Base X [mm]",ylabel="Base Y [mm]",zlabel="Base Z [mm]",title=title)
    ax.set_box_aspect(np.maximum(np.ptp(points,axis=0),1));fig.tight_layout();fig.savefig(output,dpi=150);plt.close(fig)


def write_targets_csv(record, path):
    with Path(path).open("w",newline="") as stream:
        writer=csv.writer(stream);writer.writerow(["id","x_mm","y_mm","z_mm","ik_fk_error_mm"])
        for t in record["targets"]:writer.writerow([t["id"],*(np.array(t["xyz_m"])*1000),t["ik_fk_error_mm"]])


def check_serial(port, serial_number):
    from serial.tools import list_ports
    entries=[item for item in list_ports.comports() if item.serial_number==serial_number
             and (port is None or item.device==port)]
    if len(entries)!=1:
        raise SafetyError("Follower USB serial mismatch or missing port; do not use ttyACM ordering as identity")
    return entries[0].device


@contextmanager
def keyboard_commands():
    """Single-key commands without a blocking input() in the active HOLD loop."""
    import termios
    import tty
    stream = sys.stdin
    previous = None
    if stream.isatty():
        previous = termios.tcgetattr(stream.fileno())
        tty.setcbreak(stream.fileno())  # Keep Ctrl+C signal handling enabled.

    def poll():
        if not select.select([stream], [], [], 0)[0]:
            return None
        # Avoid TextIOWrapper read-ahead hiding queued keys from select().
        key = os.read(stream.fileno(), 1).decode("ascii", errors="ignore")
        if not key:
            raise SafetyError("Console closed; releasing arm torque")
        return key.lower()

    try:
        yield poll
    finally:
        if previous is not None:
            termios.tcsetattr(stream.fileno(), termios.TCSADRAIN, previous)


class LiveArmControl:
    """Existing P+gravity HOLD, bounded commands and fault checks every cycle."""

    def __init__(self, cfg, ik, gravity, mapping, motor, hardware_limits,
                 initial_deg, gripper_raw, max_speed_deg_s, clock=None,
                 enforce_urdf_limits=False, experimental=False):
        self.cfg, self.ik, self.mapping, self.motor = cfg, ik, mapping, motor
        self.controller = BPDeltaController(cfg.k_ext, cfg.q_corr_clamp_deg, gravity, experimental=experimental)
        self.hardware_limits = hardware_limits
        self.enforce_urdf_limits = enforce_urdf_limits
        self.gripper_raw = int(gripper_raw)
        self.max_speed_deg_s = max_speed_deg_s
        self.last_speed_deg_s = max_speed_deg_s
        self.clock = clock or time.monotonic
        self.last_command = np.asarray(initial_deg).copy()
        self.last_actual = self.last_command.copy()
        self.progress_anchor = self.last_actual.copy()
        self.enabled_at = self.clock()
        self.progress_times = np.full(5, self.enabled_at)
        self.last_tick = self.enabled_at
        self.tick_count = 0

    def tick(self, nominal_deg):
        now = self.clock()
        actual, raw, transform = sample_actual(
            self.motor, self.mapping, self.ik, enforce_urdf_limits=self.enforce_urdf_limits)
        require_hardware_positions(raw, self.hardware_limits)
        nominal_deg = finite_vector(nominal_deg, 5, "nominal arm angles")
        if self.enforce_urdf_limits:
            require_joint_limits(np.deg2rad(nominal_deg), self.ik.joint_names, self.ik.safe_limits)
        commanded = self.controller.compute_hold(nominal_deg, actual)
        # Only the initial support is ramped, not reset at each target.
        ramp = min(1.0, max(0.0, now - self.enabled_at))
        commanded = nominal_deg + (commanded - nominal_deg) * ramp
        if self.enforce_urdf_limits:
            require_joint_limits(np.deg2rad(commanded), self.ik.joint_names, self.ik.safe_limits)
        dt = max(0.0, min(now-self.last_tick, self.cfg.control_period_s))
        step = self.max_speed_deg_s * dt
        commanded = np.clip(commanded, self.last_command-step, self.last_command+step)
        allowed_motion = 2 + max(self.max_speed_deg_s, self.last_speed_deg_s)*self.cfg.control_period_s
        if np.max(np.abs(actual-self.last_actual)) > allowed_motion:
            raise SafetyError("Unexpected rapid motion")
        progressed = np.abs(actual-self.progress_anchor) > .15
        self.progress_times[progressed] = now
        self.progress_anchor[progressed] = actual[progressed]
        stalled = (np.abs(commanded-actual) > 5) & (now-self.progress_times > 1)
        if np.any(stalled):
            raise SafetyError("Possible joint stall; no force increase/retry")
        if not self.mapping.gripper_open_raw <= int(raw["gripper"]) <= self.mapping.gripper_closed_raw:
            raise SafetyError("Gripper drifted outside confirmed range")
        goals = self.mapping.arm_degrees_to_raw_ticks(
            self.mapping.urdf_degrees_to_raw_degrees(commanded))
        goals["gripper"] = self.gripper_raw
        for name, value in goals.items():
            lo, hi = self.hardware_limits[name]
            if not lo <= value <= hi:
                raise SafetyError(f"{name} hardware goal limit")
        if self.tick_count % 10 == 0:
            status = self.motor.bus.sync_read("Status", list(ARM_JOINTS), normalize=False)
            torque = self.motor.bus.sync_read("Torque_Enable", list(ARM_JOINTS), normalize=False)
            if set(status) != set(ARM_JOINTS) or any(int(v) != 0 for v in status.values()):
                raise SafetyError("Motor status fault")
            if set(torque) != set(ARM_JOINTS) or any(int(v) != 1 for v in torque.values()):
                raise SafetyError("Arm torque unexpectedly disabled")
        self.motor.write_goal_ticks(goals)
        self.last_command = commanded.copy()
        self.last_actual = actual.copy()
        self.last_tick = now
        self.last_speed_deg_s = self.max_speed_deg_s
        self.tick_count += 1
        return actual, transform


def require_hardware_positions(raw, hardware_limits):
    checked = require_raw_goal_ticks(raw, ALL_MOTORS)
    for name, value in checked.items():
        lo, hi = hardware_limits[name]
        if not 0 <= lo < hi <= 4095:
            raise SafetyError(f"{name} invalid EEPROM position limits: {lo}..{hi}")
        if not lo <= value <= hi:
            raise SafetyError(f"{name} measured raw={value} outside EEPROM limits {lo}..{hi}")
    return checked


def boundary_return_plan(raw, hardware_limits, mapping, *,
                         max_outside_ticks=RECOVERY_MAX_OUTSIDE_TICKS,
                         timeout_s=RECOVERY_TIMEOUT_S):
    """Inward-only return, not an expanded execution envelope.

    EEPROM bounds are not physical collision certificates. Operator must
    support the arm and clear this return AND the subsequent start path.
    Every commanded goal remains inside the unchanged EEPROM bounds.
    Legacy recovery is capped at 64 ticks/3s; tuner alignment removes only
    these initial-pose/duration gates, never the inward path/fault checks.
    """
    initial = require_raw_goal_ticks(raw, ALL_MOTORS)
    if not mapping.gripper_open_raw <= initial["gripper"] <= mapping.gripper_closed_raw:
        raise SafetyError("Recovery cannot move/recover the gripper outside 1000..4000")
    goals = initial.copy(); affected = {}
    for name, value in initial.items():
        lo, hi = hardware_limits[name]
        if not 0 <= lo < hi <= 4095:
            raise SafetyError(f"{name} invalid EEPROM position limits: {lo}..{hi}")
        if lo <= value <= hi:
            continue
        distance = lo-value if value < lo else value-hi
        if name == "gripper" or (max_outside_ticks is not None and distance > max_outside_ticks):
            raise SafetyError(f"{name} outside EEPROM by {distance} raw; bounded recovery allows at most {max_outside_ticks} on ARM joints. Support/reposition manually; no limit writes")
        if hi-lo < 2*RECOVERY_INSET_TICKS:
            raise SafetyError(f"{name} EEPROM interval too narrow for recovery")
        direction = 1 if value < lo else -1
        goals[name] = lo+RECOVERY_INSET_TICKS if direction == 1 else hi-RECOVERY_INSET_TICKS
        affected[name] = {"initial_raw":value, "goal_raw":goals[name], "direction":direction,
                          "outside_ticks":distance, "eeprom_limits":[lo, hi]}
    require_hardware_positions(goals, hardware_limits)
    return {"initial_raw":initial, "goals":goals, "affected":affected,
            "max_outside_ticks":max_outside_ticks,"timeout_s":timeout_s}


def startup_return_plan(raw, hardware_limits, mapping):
    """Tuner start alignment: no model-angle/64-tick initial-pose gate.

    Preserve valid 0..4095 encoder values, gripper bounds and EEPROM goal
    bounds. Only command inward from an observed arm overrun, without changing
    EEPROM limits or motor velocity/acceleration. Wait while progress continues.
    """
    return boundary_return_plan(raw, hardware_limits, mapping,
                                max_outside_ticks=None, timeout_s=None)


def prepare_boundary_profile(motor, plan, snapshots):
    """Snapshot before any writes; slow only the affected arm motors."""
    registers = ("Goal_Velocity", "Goal_Time", "Acceleration")
    originals = {name:{r:int(motor.bus.read(r,name,normalize=False)) for r in registers}
                 for name in plan["affected"]}
    for name, original in originals.items():
        if not (0 <= original["Goal_Velocity"] <= 32767 and
                0 <= original["Goal_Time"] <= 65535 and 0 <= original["Acceleration"] <= 255):
            raise SafetyError(f"{name} invalid original motion profile; recovery refused")
    snapshots.update(originals)
    for name, original in snapshots.items():
        # Reuse the existing PAC jog's conservative nonzero velocity/acceleration
        # settings. Zero velocity can mean unlimited. Never increase torque/PID.
        velocity = min(50, original["Goal_Velocity"]) if original["Goal_Velocity"] > 0 else 50
        acceleration = min(5, original["Acceleration"]) if original["Acceleration"] > 0 else 5
        motor.write_motion_profile(name, {"Goal_Time":0,"Goal_Velocity":velocity,"Acceleration":acceleration})
        for register, value in {"Goal_Time":0,"Goal_Velocity":velocity,"Acceleration":acceleration}.items():
            if int(motor.bus.read(register,name,normalize=False)) != value:
                raise SafetyError(f"{name} recovery {register} readback mismatch")


def restore_boundary_profile(motor, snapshots):
    """Never restores a goal, torque state, homing or EEPROM limit."""
    for name, original in snapshots.items():
        motor.write_motion_profile(name, original)
        for register, value in original.items():
            if int(motor.bus.read(register,name,normalize=False)) != value:
                raise SafetyError(f"{name} profile restore {register} mismatch")
    snapshots.clear()


def return_inside_boundary(motor, plan, cfg, mapping, ik, hardware_limits, poll, writer, stream):
    """Monitored inward phase permitting only the initially observed overrun."""
    start = time.monotonic(); next_tick = start; settled_at = None; next_notice = 2.
    progress = {name:0 for name in plan["affected"]}
    anchors = dict(progress); progress_at = {name:start for name in progress}
    nominal_encoder = [(plan["goals"][name]-(mapping.calibration[name]["range_min"]+
                        mapping.calibration[name]["range_max"])/2)*360/4095 for name in ARM_JOINTS]
    nominal = mapping.raw_degrees_to_urdf_degrees(nominal_encoder)
    desired = ik.forward_kinematics(np.deg2rad(nominal))
    label = "시작 정렬: 기존 속도로 경계 안쪽 복귀" if plan['max_outside_ticks'] is None else "경계 안쪽 저속 복귀"
    print(label+":", {n:(v["initial_raw"],v["goal_raw"]) for n,v in plan["affected"].items()})
    while True:
        if poll() == "q":raise SafetyError("Operator requested OFF during boundary recovery")
        now = time.monotonic()
        actual, raw, pose = sample_actual(motor,mapping,ik,enforce_urdf_limits=False)
        raw = require_raw_goal_ticks(raw, ALL_MOTORS)
        if not mapping.gripper_open_raw <= raw["gripper"] <= mapping.gripper_closed_raw:
            raise SafetyError("Gripper drift during recovery")
        for name in ALL_MOTORS:
            lo, hi = hardware_limits[name]
            if name in plan["affected"]:
                item = plan["affected"][name]
                moved = item["direction"]*(raw[name]-item["initial_raw"])
                expected = abs(item["goal_raw"]-item["initial_raw"])
                if moved < progress[name]-RECOVERY_JITTER_TICKS or moved > expected+RECOVERY_JITTER_TICKS:
                    raise SafetyError(f"{name} recovery moved away/overshot its bounded path")
                progress[name] = max(progress[name],moved)
                if progress[name]-anchors[name] > 2:
                    anchors[name] = progress[name]; progress_at[name] = now
                if abs(raw[name]-item["goal_raw"]) > RECOVERY_JITTER_TICKS and now-progress_at[name] > .8:
                    raise SafetyError(f"{name} recovery stalled; no force increase/retry")
            else:
                if not lo <= raw[name] <= hi or abs(raw[name]-plan["initial_raw"][name]) > 32:
                    raise SafetyError(f"{name} unexpected drift during boundary recovery")
        status = motor.bus.sync_read("Status",list(ARM_JOINTS),normalize=False)
        torque = motor.bus.sync_read("Torque_Enable",list(ARM_JOINTS),normalize=False)
        if set(status) != set(ARM_JOINTS) or any(int(v) != 0 for v in status.values()):
            raise SafetyError("Motor status fault during recovery")
        if set(torque) != set(ARM_JOINTS) or any(int(v) != 1 for v in torque.values()):
            raise SafetyError("Arm torque disabled during recovery")
        delta = (pose[:3,3]-desired[:3,3])*1000
        row = {"run_id":0,"point_id":0,"elapsed_s":now-start,"stage":"boundary_recovery",
               "dx_mm":delta[0],"dy_mm":delta[1],"dz_mm":delta[2],
               "trajectory_error_mm":float(np.linalg.norm(delta)),"fixed_target_error_mm":float(np.linalg.norm(delta))}
        row.update({f"actual_{n}_deg":actual[i] for i,n in enumerate(ARM_JOINTS)})
        row.update({f"nominal_{n}_deg":nominal[i] for i,n in enumerate(ARM_JOINTS)})
        writer.writerow(row);stream.flush()
        inside = all(hardware_limits[n][0] <= raw[n] <= hardware_limits[n][1] for n in ALL_MOTORS)
        arrived = inside and all(abs(raw[n]-item["goal_raw"]) <= RECOVERY_JITTER_TICKS for n,item in plan["affected"].items())
        if arrived:
            settled_at = now if settled_at is None else settled_at
            if now-settled_at >= .1:
                require_hardware_positions(raw,hardware_limits)
                return actual, {"status":"REACHED","elapsed_s":now-start,"actual_raw":raw,"plan":plan}
        else:
            settled_at = None
        if plan['timeout_s'] is not None and now-start >= plan['timeout_s']:
            raise SafetyError("Boundary recovery timed out; no start move attempted")
        if plan['timeout_s'] is None and now-start >= next_notice:
            remaining={n:abs(raw[n]-item['goal_raw']) for n,item in plan['affected'].items()}
            print(f"시작 정렬 안쪽 복귀 계속 중: {now-start:.1f}초 / 남은 raw {remaining}; 기존 속도 유지, q: 해제")
            next_notice=now-start+2.
        next_tick += cfg.control_period_s;time.sleep(max(0,next_tick-time.monotonic()))


def sample_actual(motor, mapping, ik, *, enforce_urdf_limits=True):
    degrees=motor.read_present_positions(normalized=True)
    raw=motor.read_present_positions(normalized=False)
    q_deg=mapping.raw_dict_to_urdf_degrees(degrees.positions)
    if enforce_urdf_limits:
        try:
            require_joint_limits(np.deg2rad(q_deg),ik.joint_names,ik.safe_limits)
        except SafetyError as exc:
            raise SafetyError(f"{exc}; measured URDF degrees={np.round(q_deg,3).tolist()}") from exc
    return q_deg,raw.positions,ik.forward_kinematics(np.deg2rad(q_deg))


def require_nominal_raw_margin(mapping, hardware_limits, nominal_deg, label):
    """Check the requested pose AND support/feedback reserve before enabling."""
    nominal = finite_vector(nominal_deg, 5, label)
    for sign in (-1, 1):
        ticks = mapping.arm_degrees_to_raw_ticks(mapping.urdf_degrees_to_raw_degrees(
            nominal + sign*JOINT_RESERVE_DEG))
        for name, value in ticks.items():
            lo, hi = hardware_limits[name]
            if not lo <= value <= hi:
                raise SafetyError(f"{label}: {name} target/correction exceeds EEPROM limits {lo}..{hi}")


def move_to_deploy_start(live, cfg, ik, poll, writer, stream, min_seconds):
    """Disable the model-angle gate ONLY for saved-start alignment.

    Hardware goal bounds, existing fault checks and OFF remain enforced.
    Restore the requested normal-trial policy even on cancellation/failure.
    """
    previous = getattr(live, 'enforce_urdf_limits', False)
    live.enforce_urdf_limits = False
    try:
        return _move_to_deploy_start(live, cfg, ik, poll, writer, stream, min_seconds)
    finally:
        live.enforce_urdf_limits = previous


def _move_to_deploy_start(live, cfg, ik, poll, writer, stream, min_seconds):
    """Measured pose -> saved start -> wait for measured arrival, not a deadline.

    Keep the same goal/controller/speed while a slower motor catches up.
    Existing live.tick fault/stall/raw checks and operator OFF remain in force.
    """
    q_from = live.last_actual.copy()
    q_goal = cfg.start_urdf_deg.copy()
    goal_pose = ik.forward_kinematics(np.deg2rad(q_goal))
    duration = move_duration(q_from, q_goal, min_seconds, live.max_speed_deg_s)
    # Support ramps during the move; use deploy's 0.5s arrival settle rather
    # than adding another 2s presettle after the requested fast start move.
    settle_seconds = float(cfg.deployment["motor"]["settle_duration_s"])
    print(f"DEPLOY 시작 자세로 이동: {np.round(q_goal,3).tolist()}° / 궤적 {duration:.1f}초, 실제 도착까지 유지, q: 해제")
    start = time.monotonic()
    next_tick = start
    last_actual = q_from
    arrival_since = None
    next_notice = duration+settle_seconds
    while True:
        if poll() == "q":
            raise SafetyError("Operator requested torque OFF during start move")
        elapsed = time.monotonic()-start
        u = np.clip(elapsed/duration, 0, 1)
        fraction = 10*u**3-15*u**4+6*u**5
        nominal = q_from + (q_goal-q_from)*fraction
        last_actual, transform = live.tick(nominal)
        d = (transform[:3,3]-goal_pose[:3,3])*1000
        trajectory_error = float(np.linalg.norm(transform[:3,3]-ik.forward_kinematics(np.deg2rad(nominal))[:3,3])*1000)
        row = {"run_id":0,"point_id":0,"elapsed_s":elapsed,
               "stage":"start_move" if elapsed<duration else "start_hold",
               "dx_mm":d[0],"dy_mm":d[1],"dz_mm":d[2],
               "trajectory_error_mm":trajectory_error,"fixed_target_error_mm":float(np.linalg.norm(d))}
        row.update({f"actual_{n}_deg":last_actual[i] for i,n in enumerate(ARM_JOINTS)})
        row.update({f"nominal_{n}_deg":nominal[i] for i,n in enumerate(ARM_JOINTS)})
        writer.writerow(row);stream.flush()
        error = last_actual-q_goal
        max_error = float(np.max(np.abs(error)))
        if elapsed >= duration:
            if max_error <= 5:
                if arrival_since is None:
                    arrival_since = elapsed
                if elapsed-arrival_since >= settle_seconds-1e-9:
                    break
            else:
                arrival_since = None
            if elapsed >= next_notice:
                print(f"시작 자세 복귀 계속 중: 경과 {elapsed:.1f}초 / 최대 관절 오차 {max_error:.2f}°; 도착까지 토크 유지, q: 해제")
                next_notice = elapsed+2
        next_tick += cfg.control_period_s
        time.sleep(max(0,next_tick-time.monotonic()))
    error = last_actual-q_goal
    print("시작 자세 도착; 관절 오차(deg):", np.round(error,3).tolist())
    return {"status":"REACHED","source":"config/physical_start.json", "target_urdf_deg":q_goal.tolist(),
            "from_urdf_deg":q_from.tolist(),"actual_urdf_deg":last_actual.tolist(),
            "joint_error_deg":error.tolist(),"move_duration_s":duration,"settle_duration_s":settle_seconds,
            "actual_arrival_seconds":elapsed,"extra_arrival_wait_seconds":max(0.,elapsed-duration-settle_seconds),
            "max_speed_deg_s":live.max_speed_deg_s,
            "arrival_tolerance_deg":5.0}


def read_only_preflight(cfg, mapping, ik, record, port, enforce_urdf_limits=False):
    motor=MotorIO(port,cfg.motor_calibration,cfg.deployment["motor"]["pid"],disable_torque_on_disconnect=False)
    calibration=json.loads(cfg.motor_calibration.read_text())
    hardware_limits={}
    try:
        motor.connect(permit_motion=False,read_only=True)
        for name in ALL_MOTORS:
            for register, expected in [("Model_Number",777),("Operating_Mode",0),("Torque_Enable",0),("Status",0),("Homing_Offset",calibration[name]["homing_offset"])]:
                actual=motor.bus.read(register,name,normalize=False)
                if int(actual)!=int(expected):raise SafetyError(f"{name} {register}={actual}, expected {expected}; no writes performed")
            hardware_limits[name]=(int(motor.bus.read("Min_Position_Limit",name,normalize=False)),int(motor.bus.read("Max_Position_Limit",name,normalize=False)))
        q,raw,_=sample_actual(motor,mapping,ik,enforce_urdf_limits=enforce_urdf_limits and record.get('direct_target',False))
        if record.get('start_alignment', False):
            plan = startup_return_plan(raw,hardware_limits,mapping)
            if plan['affected']:
                print('시작 정렬: 현재 팔 자세의 64 raw 차단 없음; 안쪽 목표만 사용:',plan['affected'])
        elif record.get("recover_start", False):
            plan = boundary_return_plan(raw,hardware_limits,mapping)
            if plan["affected"]:
                print("명시적 시작 복구: 경계 바깥 관절",plan["affected"],"— 위치 한도는 변경하지 않습니다.")
        else:
            require_hardware_positions(raw, hardware_limits)
        print("현재 URDF 각도 [pan, lift, elbow, wrist, roll]:", np.round(q,3).tolist())
        outside=[name for i,name in enumerate(ik.joint_names)
                 if not ik.safe_limits[name][0] <= np.deg2rad(q[i]) <= ik.safe_limits[name][1]]
        if outside and not enforce_urdf_limits:
            print("WARNING: URDF 모델 범위 밖:", ", ".join(outside),
                  "— 팔 각도 차단 해제됨; EEPROM/raw 한도 유지. 실제 기구 여유와 좌표 매핑을 확인하세요.")
        if not mapping.gripper_open_raw <= raw["gripper"] <= mapping.gripper_closed_raw:
            raise SafetyError("Measured gripper raw is outside confirmed 1000..4000")
        if not record.get("direct_target", False):
            require_nominal_raw_margin(mapping, hardware_limits, cfg.start_urdf_deg, "Deploy start")
        for t in record["targets"]:
            require_nominal_raw_margin(mapping, hardware_limits,
                                       np.rad2deg(t["ik_reference_q_rad"]), f"Target {t['id']}")
        return q,raw,hardware_limits
    finally:
        if motor.connected:motor.disconnect()


def execute(cfg, ik, gravity, mapping, record, args, output, *, sweep=None):
    if not args.confirm_live_io or not args.environment_cleared:
        raise SafetyError("execute requires --confirm-live-io and --environment-cleared")
    measurement=validate_measurement_policy(sweep.search.get("measurement",{}) if sweep is not None else {})
    settled_mode=measurement["mode"]=="settled"
    move_seconds = args.move_seconds
    finish = args.finish or ("release" if cfg.deployment["motor"]["disable_torque_on_disconnect"] else "hold")
    if not (.5<=move_seconds<=60 and .1<=args.settle_seconds<=10 and .1<=args.max_speed_deg_s<=90):
        raise SafetyError("Invalid bounded timing or speed")
    if not (.5 <= args.start_seconds <= 30 and .1 <= args.start_max_speed_deg_s <= 90):
        raise SafetyError("Invalid start move duration/speed; speed cap is 90deg/s")
    direct_xyz = getattr(args, "target_mm", None)
    if sweep is not None and (direct_xyz is not None or args.start_only):
        raise SafetyError("Parameter sweep uses the fixed 20 targets, not direct/start-only mode")
    recover_start = getattr(args, "recover_start", False)
    if recover_start and (direct_xyz is not None or args.arm_angle_limits != "hardware"):
        raise SafetyError("--recover-start requires hardware angle policy and cannot combine with --target-mm; recover saved start first")
    if direct_xyz is not None:
        finite_vector(direct_xyz, 3, "target XYZ millimetres")
        if getattr(args, "start_only", False):
            raise SafetyError("--target-mm and --start-only are mutually exclusive")
    port = check_serial(args.port,args.serial_number)
    enforce_urdf_limits = args.arm_angle_limits == "urdf"
    start_only = getattr(args, "start_only", False)
    preflight_record = {**record, "targets": [], "direct_target": direct_xyz is not None} if start_only or direct_xyz is not None else record
    start_alignment = sweep is not None
    if start_alignment:
        preflight_record = {**preflight_record, 'start_alignment':True}
    if recover_start:
        preflight_record = {**preflight_record, "recover_start":True}
    initial,raw,hardware_limits=read_only_preflight(cfg,mapping,ik,preflight_record,port,enforce_urdf_limits)
    if start_alignment:
        startup_return_plan(raw,hardware_limits,mapping)
    elif recover_start:
        boundary_return_plan(raw,hardware_limits,mapping)
    if direct_xyz is not None:
        target = single_target(cfg, ik, direct_xyz, initial)
        require_nominal_raw_margin(mapping, hardware_limits, np.rad2deg(target["ik_reference_q_rad"]), "Direct target")
        record = {**record, "targets": [target], "direct_target": True,
                  "definition": "One user XYZ goal from current pose, with measured preflight TCP orientation; 90% planning bounds and 6deg reserve.",
                  "orientation": "Preserve preflight measured orientation; base-frame rotation-error X/Y constrained, yaw free"}
    else:
        require_nominal_raw_margin(mapping, hardware_limits, cfg.start_urdf_deg, "Deploy start")
    print(f"Follower={port}, serial={args.serial_number}; teleop calibration + configured motor/URDF zero mapping.")
    if cfg.motor_mapping.get("provenance", {}).get("wrist_roll_alignment"):
        print("손목 회전 정렬: 기존 모터 목표 대비 -90° (그리퍼 앞방향 기준 +90°), 공통 URDF 영점 매핑 적용.")
    print(f"READ-ONLY preflight PASS. Arm angle policy={args.arm_angle_limits}; EEPROM/raw limits, homing/calibration, USB serial and torque-off checked.")
    print("Gripper will not move. Support the arm, clear the complete swept volume, keep power cutoff ready.")
    if start_alignment:
        print('튜닝 시작 정렬: URDF 각도/현재 팔 자세의 64 raw 차단 없음. 기존 속도 유지; EEPROM 안쪽 목표·그리퍼 한도·정체/역방향/OFF 검사는 유지합니다.')
    elif recover_start:
        print(f"--recover-start: 한도 밖 {RECOVERY_MAX_OUTSIDE_TICKS} raw 이내만 임시 저속으로 안쪽 복귀 후 시작 자세 이동. 팔을 받치세요; 정체/역방향이면 OFF.")
    print(f"{'자동 연속' if args.auto else '목표마다 확인'} / 완료 후 {finish.upper()} / q 또는 Ctrl+C: 팔 토크 OFF")
    if direct_xyz is not None:
        print(f"현재 자세 → 입력한 XYZ {direct_xyz} mm로 바로 이동; 시작 자세 이동 없음. 전체 경로를 비우세요.")
    else:
        print("현재 자세 → 저장된 deploy 시작 자세" + ("까지만 이동합니다; 20개 시험 없음." if start_only else " → 20개 목표 순서로 이동합니다.") + " 전체 경로를 비우세요.")
    print(f"목표 이동 {move_seconds:.2f}s + 측정 {args.settle_seconds:.2f}s; 명령 속도 상한 {args.max_speed_deg_s:g}°/s. 큰 이동은 상한에 맞춰 연장합니다.")
    prompt = "입력 좌표로 이동" if direct_xyz is not None else ("시작 자세만 이동" if start_only else "시작 자세 이동 + 20개 시험")
    if not getattr(args, "yes", False):
        if input(prompt + ": Enter / 취소: q: ").strip():raise SafetyError("Cancelled")
    else:
        print("--yes: 명시적 live/environment 확인 후 Enter 대기 없이 이동합니다.")
    motor=MotorIO(port,cfg.motor_calibration,cfg.deployment["motor"]["pid"],disable_torque_on_disconnect=True,
                  **({"experimental_pid":True} if sweep is not None else {}))
    result={"status":"INCOMPLETE","fingerprints":fingerprints(cfg),"measurement":"Encoder Present_Position -> calibrated FK, NOT external physical TCP metrology", "rows":[],"runs_completed":0,"finish_policy":finish,"automatic":args.auto,"port":port,"target_joint_limit_ratio":record["joint_limit_ratio"],"arm_angle_limit_policy":args.arm_angle_limits,"execution_joint_limit_ratio":ik.DEFAULT_LIMIT_MARGIN_RATIO if enforce_urdf_limits else None,"initial_urdf_deg":initial.tolist(),"hardware_raw_limits":hardware_limits}
    active=False
    recovery_profiles = {}
    result["start_only"] = start_only
    result["recover_start"] = recover_start
    result['start_alignment'] = start_alignment
    result["direct_target"] = direct_xyz is not None
    result["motion_profile"] = {"move_seconds":move_seconds,"settle_seconds":args.settle_seconds,"max_speed_deg_s":args.max_speed_deg_s}
    result["measurement_policy"]=measurement
    try:
        motor.connect(permit_motion=True)
        q,raw,_=sample_actual(motor,mapping,ik,enforce_urdf_limits=enforce_urdf_limits and direct_xyz is not None)
        recovery_plan = (startup_return_plan(raw,hardware_limits,mapping) if start_alignment else
                         boundary_return_plan(raw,hardware_limits,mapping) if recover_start else None)
        if recovery_plan is None:
            require_hardware_positions(raw, hardware_limits)
        # Torque was OFF during confirmation. Supporting/repositioning the arm
        # is expected: rebase to the fresh pose instead of the stale snapshot.
        result["torque_enable_urdf_deg"] = q.tolist()
        result["confirmation_delta_deg"] = (q-initial).tolist()
        print("토크 켜기 직전 최신 각도:", np.round(q,3).tolist())
        if direct_xyz is not None:
            # Replan closest IK solution from the fresh torque-OFF pose, keeping
            # the orientation explicitly previewed before confirmation.
            target = single_target(cfg, ik, direct_xyz, q, record["targets"][0]["rotation_matrix"])
            require_nominal_raw_margin(mapping, hardware_limits, np.rad2deg(target["ik_reference_q_rad"]), "Direct target")
            record["targets"] = [target]
        (output/"requested_targets.json").write_text(json.dumps(record,indent=2)+"\n")
        write_targets_csv(record,output/"targets.csv")
        grip=int(raw["gripper"])
        if recovery_plan and recovery_plan["affected"]:
            result["boundary_recovery"] = {"status":"PREPARING","plan":recovery_plan}
            if not start_alignment:
                prepare_boundary_profile(motor,recovery_plan,recovery_profiles)
            result['boundary_recovery']['motion_profiles_changed'] = bool(recovery_profiles)
            result["boundary_recovery"]["original_motion_profiles"] = {n:dict(v) for n,v in recovery_profiles.items()}
            motor.write_goal_ticks(recovery_plan["goals"])
        else:
            motor.write_goal_ticks({name:int(raw[name]) for name in ALL_MOTORS})
        # A missing acknowledgement can still mean that torque was enabled.
        # Mark the attempt BEFORE the call so every fault path attempts OFF.
        active=True;result["direct_arm_torque_enable_attempted"]=True
        motor.bus.enable_torque(list(ARM_JOINTS),num_retry=2)
        live=LiveArmControl(cfg,ik,gravity,mapping,motor,hardware_limits,q,grip,args.max_speed_deg_s,
                            enforce_urdf_limits=enforce_urdf_limits,experimental=sweep is not None)
        nominal_hold=q.copy()
        with keyboard_commands() as poll, (output/"samples.csv").open("w",newline="") as stream:
            fields=["run_id","point_id","elapsed_s","stage","dx_mm","dy_mm","dz_mm","trajectory_error_mm","fixed_target_error_mm"]+[f"actual_{n}_deg" for n in ARM_JOINTS]+[f"nominal_{n}_deg" for n in ARM_JOINTS]
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            if recovery_plan and recovery_plan["affected"]:
                result["boundary_recovery"]["status"] = "MOVING"
                original_profiles = result["boundary_recovery"]["original_motion_profiles"]
                q, info = return_inside_boundary(motor,recovery_plan,cfg,mapping,ik,hardware_limits,poll,writer,stream)
                result["boundary_recovery"] = {**info,"original_motion_profiles":original_profiles,
                                               "motion_profiles_changed":bool(original_profiles)}
                restore_boundary_profile(motor,recovery_profiles)
                result["boundary_recovery"]["motion_profiles_restored"] = True
                live=LiveArmControl(cfg,ik,gravity,mapping,motor,hardware_limits,q,grip,args.max_speed_deg_s,
                                    enforce_urdf_limits=enforce_urdf_limits,experimental=sweep is not None)
                print("EEPROM 범위 안 복귀 확인. " + ("기존 속도 설정 그대로 저장된 시작 자세로 이동합니다." if start_alignment else "임시 저속 해제 후 저장된 시작 자세로 이동합니다."))
            elif recover_start:
                result["boundary_recovery"] = {"status":"SKIPPED_ALREADY_INSIDE"}
            if direct_xyz is not None:
                result["startup"] = {"status":"SKIPPED_DIRECT_TARGET", "from_urdf_deg":q.tolist()}
                nominal_hold = q.copy()
            else:
                result["startup"] = {"status":"MOVING","target_urdf_deg":cfg.start_urdf_deg.tolist()}
                trial_speed=live.max_speed_deg_s
                live.max_speed_deg_s=args.start_max_speed_deg_s
                try:
                    result["startup"] = move_to_deploy_start(live,cfg,ik,poll,writer,stream,args.start_seconds)
                finally:
                    live.max_speed_deg_s=trial_speed
                nominal_hold = cfg.start_urdf_deg.copy()
            (output/"hardware_report.json").write_text(json.dumps(result,indent=2)+"\n")
            if start_only:
                result["status"] = "START_ONLY_COMPLETE"
                result["torque_state"] = "HOLDING" if finish == "hold" else "RELEASING"
                (output/"hardware_report.json").write_text(json.dumps(result,indent=2)+"\n")
                if finish == "hold":
                    print("시작 자세만 유지 중. 방향 확인 후 팔을 받치고 q: 토크 OFF 종료. 20개 시험은 실행하지 않습니다.")
                    goal = ik.forward_kinematics(np.deg2rad(nominal_hold))
                    hold_start = time.monotonic(); next_tick = hold_start
                    while poll() != "q":
                        actual, transform = live.tick(nominal_hold)
                        d = (transform[:3,3]-goal[:3,3])*1000
                        row = {"run_id":0,"point_id":0,"elapsed_s":time.monotonic()-hold_start,
                               "stage":"start_only_hold","dx_mm":d[0],"dy_mm":d[1],"dz_mm":d[2],
                               "trajectory_error_mm":float(np.linalg.norm(d)),"fixed_target_error_mm":float(np.linalg.norm(d))}
                        row.update({f"actual_{n}_deg":actual[i] for i,n in enumerate(ARM_JOINTS)})
                        row.update({f"nominal_{n}_deg":nominal_hold[i] for i,n in enumerate(ARM_JOINTS)})
                        writer.writerow(row);stream.flush()
                        next_tick += cfg.control_period_s;time.sleep(max(0,next_tick-time.monotonic()))
                return result  # finally still releases torque and writes the report.
            repeat=True
            if sweep is not None:
                sweep.apply_next(live,motor,poll)
            while repeat:
                run_id=result["runs_completed"]+1
                result["status"]="INCOMPLETE"
                for target in record["targets"]:
                    print(f"[{run_id}:{target['id']}/{len(record['targets'])}] {np.round(np.array(target['xyz_m'])*1000,1)} mm")
                    if not args.auto:
                        print("현재 자세 유지 중: Enter/n 이동 / q 토크 OFF")
                        while True:
                            key=poll()
                            if key=="q":raise SafetyError("Operator requested torque OFF")
                            if key in {"\n","\r","n"}:break
                            live.tick(nominal_hold);time.sleep(cfg.control_period_s)
                    q_start,_,_=sample_actual(motor,mapping,ik,enforce_urdf_limits=enforce_urdf_limits)
                    q_goal=np.rad2deg(target["ik_reference_q_rad"])
                    duration=move_duration(q_start,q_goal,move_seconds,args.max_speed_deg_s)
                    if settled_mode:
                        print(f"  궤적 {duration:.2f}s → 실제 도착/중심 안정 대기 → 측정 {measurement['measure_seconds']:.2f}s; 속도 변경 없음")
                    else:
                        print(f"  이동 {duration:.2f}s + 측정 {args.settle_seconds:.2f}s (총 {duration+args.settle_seconds:.2f}s)")
                    start=time.monotonic();samples=[];next_tick=start;measure_start=None;next_notice=duration+args.settle_seconds
                    while True:
                        if poll()=="q":raise SafetyError("Operator requested torque OFF")
                        now=time.monotonic();elapsed=now-start;u=np.clip(elapsed/duration,0,1)
                        fraction=10*u**3-15*u**4+6*u**5
                        nominal=q_start+(q_goal-q_start)*fraction
                        actual,T=live.tick(nominal)
                        d=(T[:3,3]-target["xyz_m"])*1000
                        trajectory_error=float(np.linalg.norm(T[:3,3]-ik.forward_kinematics(np.deg2rad(nominal))[:3,3])*1000)
                        stage="move" if elapsed<duration else ("arrival_wait" if settled_mode and measure_start is None else "hold")
                        row={"run_id":run_id,"point_id":target["id"],"elapsed_s":elapsed,"stage":stage,"dx_mm":d[0],"dy_mm":d[1],"dz_mm":d[2],"trajectory_error_mm":trajectory_error,"fixed_target_error_mm":float(np.linalg.norm(d))}
                        row.update({f"actual_{n}_deg":actual[i] for i,n in enumerate(ARM_JOINTS)});row.update({f"nominal_{n}_deg":nominal[i] for i,n in enumerate(ARM_JOINTS)})
                        samples.append(row)
                        if settled_mode:
                            if measure_start is None and elapsed>=duration+args.settle_seconds and settled_arrived(samples,q_goal,measurement):
                                measure_start=elapsed;row["stage"]="hold"
                            if measure_start is None and elapsed>=next_notice:
                                print(f"  도착/안정 대기 {elapsed:.1f}s / 최대 관절 오차 {np.max(np.abs(actual-q_goal)):.2f}°")
                                next_notice=elapsed+2
                            done=measure_start is not None and elapsed-measure_start>=measurement["measure_seconds"]
                        else:
                            done=elapsed>=duration+args.settle_seconds
                        writer.writerow(row);stream.flush()
                        if done:break
                        next_tick+=cfg.control_period_s;time.sleep(max(0,next_tick-time.monotonic()))
                    nominal_hold=q_goal.copy()
                    held=[r for r in samples if r["stage"]=="hold"] if settled_mode else [r for r in samples if r["elapsed_s"]>=duration+max(0,args.settle_seconds-1)]
                    budget=[r for r in samples if duration<=r["elapsed_s"]<=duration+args.settle_seconds+cfg.control_period_s*.5]
                    xyz=np.array([[r[k] for k in ("dx_mm","dy_mm","dz_mm")] for r in held])
                    result["rows"].append({
                        "run_id":run_id,"id":target["id"],"target_xyz_m":target["xyz_m"],
                        "move_duration_s":duration,"settle_duration_s":args.settle_seconds,
                        "measurement_window_s":measurement["measure_seconds"] if settled_mode else min(1.,args.settle_seconds),
                        "measurement_mode":measurement["mode"],"actual_move_and_measure_seconds":elapsed,
                        "arrival_wait_seconds":max(0,measure_start-duration-args.settle_seconds) if settled_mode else 0.,
                        "fixed_budget_error_mm":summary([r["fixed_target_error_mm"] for r in budget]),
                        "at_three_seconds_error_mm":min(samples,key=lambda r:abs(r["elapsed_s"]-3.))["fixed_target_error_mm"] if elapsed>=3.-cfg.control_period_s*.5 else None,
                        "held_xyz_jitter_mm":float(np.linalg.norm(np.std(xyz,axis=0))),
                        "held_joint_std_deg":[float(np.std([r[f"actual_{n}_deg"] for r in held])) for n in ARM_JOINTS],
                        "last_second_mean_delta_mm":[float(np.mean([r[k] for r in held])) for k in ("dx_mm","dy_mm","dz_mm")],
                        "last_second_error_mm":summary([r["fixed_target_error_mm"] for r in held]),
                        "max_moving_tracking_error_mm":max(r["trajectory_error_mm"] for r in samples),
                        "joint_mean_error_deg":[float(np.mean([r[f"actual_{n}_deg"]-q_goal[i] for r in held])) for i,n in enumerate(ARM_JOINTS)]})
                    print(f"  평균 유지 오차 {result['rows'][-1]['last_second_error_mm']['mean']:.3f} mm")
                    (output/"hardware_report.json").write_text(json.dumps(result,indent=2)+"\n")
                result["status"]="COMPLETE";result["runs_completed"]=run_id
                result["mean_held_error_mm"]=summary([r["last_second_error_mm"]["mean"] for r in result["rows"]])
                result["torque_state"]="HOLDING" if finish=="hold" else "RELEASING"
                (output/"hardware_report.json").write_text(json.dumps(result,indent=2)+"\n")
                if sweep is not None:
                    sweep.record_trial([r for r in result["rows"] if r["run_id"]==run_id])
                    # Complete the same 20-point measurement, return with the
                    # CURRENT parameters, then change exactly one search variable.
                    returned=move_to_deploy_start(live,cfg,ik,poll,writer,stream,args.start_seconds)
                    result.setdefault("sweep_returns_to_start",[]).append({"run_id":run_id,**returned})
                    nominal_hold=cfg.start_urdf_deg.copy()
                    repeat=sweep.apply_next(live,motor,poll)
                    if repeat:
                        continue
                repeat=False
                if finish=="hold":
                    if sweep is None:
                        print(f"{len(record['targets'])}개 완료. 마지막 자세/중력보상 유지 중. r: 같은 목표 재시험 / q: 토크 OFF 종료")
                    else:
                        print("파라미터 시험 종료. 시작 자세 유지 중. q: 토크 OFF 종료")
                    hold_xyz=target["xyz_m"] if sweep is None else ik.forward_kinematics(np.deg2rad(nominal_hold))[:3,3]
                    hold_start=time.monotonic();next_tick=hold_start
                    while True:
                        key=poll()
                        if key=="q":break
                        if key=="r" and sweep is None:repeat=True;break
                        actual,T=live.tick(nominal_hold)
                        d=(T[:3,3]-hold_xyz)*1000
                        row={"run_id":run_id,"point_id":target["id"],"elapsed_s":time.monotonic()-hold_start,"stage":"post_hold","dx_mm":d[0],"dy_mm":d[1],"dz_mm":d[2],"trajectory_error_mm":float(np.linalg.norm(d)),"fixed_target_error_mm":float(np.linalg.norm(d))}
                        row.update({f"actual_{n}_deg":actual[i] for i,n in enumerate(ARM_JOINTS)});row.update({f"nominal_{n}_deg":nominal_hold[i] for i,n in enumerate(ARM_JOINTS)})
                        writer.writerow(row);stream.flush()
                        next_tick+=cfg.control_period_s;time.sleep(max(0,next_tick-time.monotonic()))
    except BaseException as exc:
        result["status"]="STOPPED";result["error"]=f"{type(exc).__name__}: {exc}"
        if result.get("boundary_recovery",{}).get("status") in {"PREPARING","MOVING"}:
            result["boundary_recovery"]["status"] = "FAILED"
        raise
    finally:
        if active:
            result["direct_arm_torque_disable_attempted"]=True
            try:
                motor.bus.disable_torque(list(ARM_JOINTS),num_retry=2)
                result["direct_arm_torque_disable_acknowledged"]=True
                result["torque_state"]="OFF"
            except Exception:
                result["torque_state"]="UNKNOWN"
                print("TORQUE OFF FAILED: CUT MOTOR POWER NOW")
        if recovery_profiles:
            # On any incomplete return, release torque BEFORE restoring profile.
            # Never restore speed while torque state is uncertain.
            can_restore = not active or result.get("direct_arm_torque_disable_acknowledged",False)
            if can_restore and motor.connected:
                try:
                    torque = motor.bus.sync_read("Torque_Enable",list(ARM_JOINTS),normalize=False)
                    can_restore = set(torque) == set(ARM_JOINTS) and all(int(v) == 0 for v in torque.values())
                except Exception:
                    can_restore = False
                result.setdefault("boundary_recovery",{})["restore_torque_off_confirmed"] = can_restore
                if not can_restore:
                    result["torque_state"] = "UNKNOWN"
            if can_restore and motor.connected:
                try:
                    restore_boundary_profile(motor,recovery_profiles)
                    result.setdefault("boundary_recovery",{})["motion_profiles_restored"] = True
                except Exception as exc:
                    result.setdefault("boundary_recovery",{})["profile_restore_error"] = str(exc)
                    print("RECOVERY PROFILE RESTORE FAILED: keep torque OFF; inspect velocity/time/acceleration before restart")
            else:
                result.setdefault("boundary_recovery",{})["motion_profiles_restored"] = False
                print("Recovery profile not restored because torque OFF is unconfirmed. CUT MOTOR POWER.")
        result["write_audit"]=asdict(motor.write_audit)
        if sweep is not None:
            # Restore trial PID only with confirmed OFF. Files, position limits,
            # homing and physical mass records never change. No EEPROM unlock
            # is performed to force a candidate PID write through a mismatch.
            off=False
            try:
                torque=motor.bus.sync_read("Torque_Enable",list(ARM_JOINTS),normalize=False)
                off=set(torque)==set(ARM_JOINTS) and all(int(v)==0 for v in torque.values())
                if not off:raise SafetyError("PID restore requires confirmed torque OFF")
                motor.set_experimental_pid(dict(cfg.deployment["motor"]["pid"]))
                result["sweep_pid_restored"]=True
            except Exception as exc:
                if not off:
                    result["torque_state"]="UNKNOWN"
                result["sweep_pid_restored"]=False
                result["sweep_pid_restore_error"]=str(exc)
                print("TUNING PID RESTORE FAILED: keep motor power OFF and inspect PID before reuse")
            result["write_audit"]=asdict(motor.write_audit)
            sweep.finish(result)
        (output/"hardware_report.json").write_text(json.dumps(result,indent=2)+"\n")
        if motor.connected:
            try:motor.disconnect()
            except Exception:print("DISCONNECT/TORQUE OFF FAILED: CUT MOTOR POWER NOW")
    return result


def parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["generate","validate","execute"],nargs="?",default="validate")
    parser.add_argument("--targets",type=Path,default=DEFAULT_TARGETS)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--regenerate",action="store_true")
    parser.add_argument("--port")
    parser.add_argument("--serial-number",default="5ABA005196")
    parser.add_argument("--confirm-live-io",action="store_true")
    parser.add_argument("--environment-cleared",action="store_true")
    parser.add_argument("--yes",action="store_true",help="Skip the Enter prompt ONLY after both explicit live/environment flags and all read-only checks pass")
    parser.add_argument("--arm-angle-limits",choices=["hardware","urdf"],default="hardware",
                        help="hardware: no URDF arm-angle execution gate; keep EEPROM/raw bounds (default). urdf: restore deploy 98%% angle gate")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--auto",dest="auto",action="store_true",help="Continuous 20-target trial (default)")
    mode.add_argument("--manual",dest="auto",action="store_false",help="Hold between targets until Enter/n")
    parser.set_defaults(auto=True)
    parser.add_argument("--finish",choices=["hold","release"],help="Default follows deploy: hold with r=repeat/q=OFF")
    parser.add_argument("--start-only",action="store_true",help="Move to saved deploy start and hold for direction inspection; NEVER runs the 20 targets")
    parser.add_argument("--recover-start",action="store_true",help="Explicit inward-only return when ARM measured raw is at most 64 ticks outside unchanged EEPROM bounds, then move to saved start; cannot combine with --target-mm")
    parser.add_argument("--target-mm",type=float,nargs=3,metavar=("X","Y","Z"),help="Execute one base-frame XYZ in millimetres DIRECTLY from current pose; preserve current orientation and skip saved-start move")
    parser.add_argument("--move-seconds",type=float,default=2.5,help="Target move profile duration (default 2.5s); speed cap can extend it")
    parser.add_argument("--start-seconds",type=float,default=3.0,help="Saved-start profile duration (default 3s); keep goal until measured arrival, so actual return may take longer")
    parser.add_argument("--start-max-speed-deg-s",type=float,default=90.0,help="Initial start move ONLY: maximum command speed, up to 90deg/s")
    parser.add_argument("--settle-seconds",type=float,default=.5,help="Target measurement hold, default 0.5s (total normally 3s)")
    parser.add_argument("--max-speed-deg-s",type=float,default=90,help="Target command speed cap, default 90deg/s, not a physical tracking guarantee")
    parser.add_argument("--samples",type=int,default=500)
    args=parser.parse_args(argv)
    if args.samples<1:parser.error("--samples must be positive")
    if args.target_mm is not None and args.mode != "execute":parser.error("--target-mm requires execute")
    if args.target_mm is not None and args.start_only:parser.error("--target-mm cannot be combined with --start-only")
    if args.recover_start and args.mode != "execute":parser.error("--recover-start requires execute")
    if args.recover_start and (args.target_mm is not None or args.arm_angle_limits != "hardware"):
        parser.error("--recover-start requires hardware angle policy and no --target-mm; recover start first")
    return args


def main():
    args=parse_args()
    cfg,ik,gravity,mapping,geometry=context()
    if args.regenerate and args.mode=="execute":raise SafetyError("Regenerate/validate offline before execute")
    if args.mode=="generate" or args.regenerate or not args.targets.is_file():
        if args.mode=="execute":raise SafetyError("Generate and validate targets offline first")
        record=generate_targets(cfg,ik,gravity,geometry)
        args.targets.parent.mkdir(parents=True,exist_ok=True);args.targets.write_text(json.dumps(record,indent=2)+"\n")
    record=load_targets(args.targets,cfg,ik)
    stamp=datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output=args.out or ROOT/"evaluation"/("ee20_offline" if args.mode!="execute" else f"ee20_hardware_{stamp}")
    output.mkdir(parents=True,exist_ok=True)
    if args.target_mm is None:
        draw_targets(record,output/"targets.png")
        write_targets_csv(record,output/"targets.csv")
    if args.mode=="execute":
        validation=ROOT/"evaluation/ee20_offline/kinematics_report.json"
        if not validation.is_file():raise SafetyError("Run offline validate before execute")
        report=json.loads(validation.read_text())
        if report["status"]!="PASS" or report["fingerprints"]!=fingerprints(cfg):raise SafetyError("Offline validation is missing/stale/failed")
        # Reuse the loaded FK model instead of loading it twice. The target
        # file was checked using 90%; execution diagnostics/optional gate use
        # deploy's 98%, with hardware-only execution by default.
        runtime_ik=ik
        ratio=ik.DEFAULT_LIMIT_MARGIN_RATIO
        runtime_ik.safe_limits={name:((lo+hi)/2-(hi-lo)/2*ratio,
                                     (lo+hi)/2+(hi-lo)/2*ratio)
                                for name,(lo,hi) in ik.PHYSICAL_JOINT_LIMITS_RAD.items()}
        report=execute(cfg,runtime_ik,gravity,mapping,record,args,output)
        if args.target_mm is not None:
            # Plot the actual requested point after motion/cleanup, not the
            # unrelated fixed grid; don't delay command onset with rendering.
            draw_targets(json.loads((output/"requested_targets.json").read_text()), output/"targets.png")
    else:
        report=validate_kinematics(cfg,ik,geometry,record,args.samples)
        (output/"kinematics_report.json").write_text(json.dumps(report,indent=2)+"\n")
    target_path = output/"requested_targets.json" if args.mode == "execute" and (output/"requested_targets.json").is_file() else args.targets
    print(json.dumps({"status":report["status"],"output":str(output),"targets":str(target_path),"hardware_measured":args.mode=="execute"},indent=2))
    return 0 if report["status"] in {"PASS","COMPLETE","START_ONLY_COMPLETE"} else 1


if __name__=="__main__":
    try:raise SystemExit(main())
    except (SafetyError,KeyboardInterrupt) as exc:raise SystemExit(f"STOP: {exc}")
