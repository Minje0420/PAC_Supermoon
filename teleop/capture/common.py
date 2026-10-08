"""Side-effect-free domain conversions and portable configuration checks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from config.runtime_config import load_runtime_config
from control.effector_geometry import EffectorGeometry
from control.gravity_compensation import GravityCompensator
from control.joint_mapping import JointMapping
from control.safety import SafetyError

ROOT = Path(__file__).resolve().parents[1]
ARM = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll')


class PortableFK:
    """Mimic-aware URDF FK used by the validated independent FK checks.

    Input radians, output base-frame metres. No IK or joint-angle clamp.
    """
    def __init__(self, geometry):
        self.geometry = geometry
        self.joint_names = list(ARM)
        self.safe_limits = {n:tuple(float(geometry.joints[n].find('limit').get(k))
                                   for k in ('lower', 'upper')) for n in ARM}

    def forward_kinematics(self, q_rad):
        q = vector(q_rad, 5)
        return self.geometry.forward(dict(zip(ARM, q)))['tcp_link']


def vector(value, size):
    value = np.asarray(value, dtype=float)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise SafetyError(f'Expected {size} finite values')
    return value


def context():
    cfg = load_runtime_config()
    identity = json.loads((ROOT/'config/handoff.json').read_text())
    mapping = JointMapping(cfg.motor_mapping_path, cfg.motor_calibration)
    geometry = EffectorGeometry(cfg.gravity_urdf)
    gravity = GravityCompensator.from_runtime_config(cfg)
    expected = identity['arm_pid']
    if cfg.deployment['motor']['pid'] != expected or cfg.k_ext != identity['k_ext']:
        raise SafetyError('Control settings disagree with handoff.json')
    if (mapping.gripper_open_raw,mapping.gripper_closed_raw) != (1000,4000):
        raise SafetyError('This same robot requires gripper raw 1000..4000')
    mass = next(m.mass_kg for m in gravity.native_inertials if m.link=='gripper_link')
    mass += sum(m.mass_kg for _,_,m in gravity.payloads)
    if not np.isclose(mass*1000,identity['effective_effector_mass_g'],atol=1e-9):
        raise SafetyError('Physical payload mass disagrees with handoff')
    if identity['gravity_support_scale'] != 1. or identity['provisional_tuning_applied']:
        raise SafetyError('Unconfirmed tuning may not replace the preserved settings')
    for mesh in geometry.robot.findall('.//mesh'):
        path=(cfg.gravity_urdf.parent/mesh.get('filename')).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise SafetyError(f'Missing/out-of-bundle mesh: {mesh.get("filename")}')
    return cfg,PortableFK(geometry),gravity,mapping,identity


def leader_target(action, mapping, invert=False):
    expected={f'{n}.pos' for n in (*ARM,'gripper')}
    if set(action)!=expected:
        raise SafetyError('Leader action must contain exactly six motor positions')
    encoder_deg=vector([action[f'{n}.pos'] for n in ARM],5)
    opened=float(action['gripper.pos'])
    if not np.isfinite(opened):raise SafetyError('Non-finite leader gripper')
    opened=float(np.clip(100-opened if invert else opened,0,100))
    return mapping.raw_degrees_to_urdf_degrees(encoder_deg),opened


def joint_state(q_urdf, grip_raw, mapping):
    return [*mapping.urdf_degrees_to_raw_degrees(q_urdf).tolist(),
            100*mapping.physical_open_fraction_from_raw(grip_raw)]


def ee_state(q_urdf, grip_raw, mapping, fk):
    pose=fk.forward_kinematics(np.deg2rad(vector(q_urdf,5)))
    yaw,pitch,roll=Rotation.from_matrix(pose[:3,:3]).as_euler('ZYX')
    return [*pose[:3,3].tolist(),float(roll),float(pitch),mapping.dataset_gripper_from_raw(grip_raw)]


def fingerprints():
    names=['config/deployment.yaml','config/physical_start.json','config/motor_mapping.json',
           'config/so_follower_calibration.json','config/effector_payload.json',
           'config/gripper.json','config/handoff.json','calibration/leader/pac_leader.json',
           'ik/urdf/so_arm_with_gopro_final.urdf']
    return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names}


def resolve_port(serial, explicit=None, ports=None):
    if ports is None:
        from serial.tools import list_ports
        ports=list_ports.comports()
    matches=[p for p in ports if p.serial_number==serial]
    if len(matches)!=1:
        raise SafetyError(f'Expected exactly one USB device with serial {serial}; found {len(matches)}')
    device=matches[0].device
    if explicit and Path(explicit).resolve()!=Path(device).resolve():
        raise SafetyError(f'Port {explicit} is not USB serial {serial}; refuse ttyACM ordering')
    return device
