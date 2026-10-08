"""Mass-sensitive gravity compensation with explicit physical payload accounting.

The old empirical position-bias-to-torque conversion is retained, not magically
recalibrated. New masses change absolute torque (including at the reference pose).
No CAD volume-like 'mass' is accepted implicitly for the custom head.
"""
import hashlib
import json

import numpy as np

from .gravity_compensation import (
    ARM_JOINTS, PITCH_JOINTS, GravityCompensator, GravityEvaluation,
    GravityModelError, LinkInertial, _readonly, _vector,
)


class PayloadGravityCompensator(GravityCompensator):
    def __init__(self, config):
        settings = config.gravity
        self.urdf_path = config.gravity_urdf
        self.joint_order = tuple(config.joint_order)
        if self.joint_order != ARM_JOINTS:
            raise GravityModelError("unexpected arm joint order")
        self.q_ref_urdf_rad = _readonly(np.deg2rad(config.start_urdf_deg))
        self.static_bias_deg = _readonly(config.static_support_bias_deg)
        self.ratio_clip = float(settings["ratio_clip"])
        self.denominator_guard_nm = float(settings["denominator_guard_nm"])
        self.gravity_m_s2 = float(settings["gravity_m_s2"])
        self.gripper_link = settings["gripper_link"]
        self.tool_reference_link = settings["tool_reference_link"]
        self.stock_moving_jaw_link = "moving_jaw_so101_v1_link"
        self._parse_urdf()
        record = json.loads(config.payload_model_path.read_text())
        if record["source_urdf_sha256"] != hashlib.sha256(self.urdf_path.read_bytes()).hexdigest():
            raise GravityModelError("payload geometry/URDF hash mismatch; regenerate effector estimates")
        native = tuple(record["native_inertial_links"])
        expected_native = {"base_link", "shoulder_link", "upper_arm_link", "lower_arm_link", "wrist_link", "gripper_link"}
        if set(native) != expected_native or len(native) != len(expected_native):
            raise GravityModelError("native mass allowlist must preserve only the existing arm and fixed-head baseline")
        by_link = {item.link: item for item in self.inertials}
        if set(native) - set(by_link):
            raise GravityModelError("native inertial link is missing")
        self.native_inertials = tuple(by_link[name] for name in native)
        self.payloads = []
        names = set()
        for item in record["payloads"]:
            name, link, mass, category = item["name"], item["link"], float(item["mass_kg"]), item["category"]
            if name in names or link not in self.links or not np.isfinite(mass) or mass <= 0:
                raise GravityModelError("invalid or duplicate physical payload")
            if category not in {"camera", "jaw"}:
                raise GravityModelError("unsupported payload category")
            names.add(name)
            self.payloads.append((name, category, LinkInertial(link, mass, _readonly(_vector(item["com_local_m"], 3, "payload CoM")))))
        if names != {"jaw_pair", "d405_body", "camera_holder"}:
            raise GravityModelError("payload ledger must account for jaws, D405 and holder exactly once")
        for name, _, mass in self.payloads:
            if name == "jaw_pair" and mass.mass_kg != float(settings["custom_jaw"]["assembly_mass_kg"]):
                raise GravityModelError("jaw mass disagrees with deployment settings")
            if name == "d405_body" and mass.mass_kg != float(settings["camera"]["mass_kg"]):
                raise GravityModelError("camera mass disagrees with deployment settings")
        self.payload_record = record
        if record["geometry"]["camera_mount_side"] != settings["camera"]["mounting_side"]:
            raise GravityModelError("camera mounting side disagrees with payload model")
        if not np.isclose(record["geometry"]["tcp_backoff_m"], settings["tcp_backoff_m"], atol=1e-12, rtol=0):
            raise GravityModelError("TCP backoff disagrees with payload model")
        poses, _, _ = self._kinematics(self.q_ref_urdf_rad)
        tool_in_root = np.linalg.inv(poses["root"]) @ poses[self.tool_reference_link]
        estimated_tcp = _vector(record["geometry"]["tcp_root_m"], 3, "estimated TCP")
        if not np.allclose(tool_in_root[:3, 3], estimated_tcp, atol=1e-10, rtol=0):
            raise GravityModelError("URDF TCP and configured contact-centre/backoff estimate disagree")
        self.pitch_indices = tuple(self.joint_order.index(name) for name in PITCH_JOINTS)
        self.calibration_reference_torque_nm = _readonly(_vector(settings["calibration_reference_torque_nm"], 5, "calibration torque"))
        self.calibration_reference_bias_deg = _readonly(config.gravity_reference_bias_deg)
        pitch = list(self.pitch_indices)
        denominators = self.calibration_reference_torque_nm[pitch]
        if np.any(np.abs(denominators) < self.denominator_guard_nm):
            raise GravityModelError("near-zero calibration gravity torque")
        if np.any(self.calibration_reference_bias_deg[pitch] * denominators >= 0):
            raise GravityModelError("calibration compensation must oppose gravity torque")
        self.degrees_per_nm = np.zeros(5)
        self.degrees_per_nm[pitch] = -self.calibration_reference_bias_deg[pitch] / denominators
        self.tau_ref_nm = _readonly(self.gravity_torque(self.q_ref_urdf_rad))
        # Do not divide by the NEW reference torque: that would cancel mass changes.
        self.gravity_reference_bias_deg = self.evaluate(self.q_ref_urdf_rad).gravity_bias_deg
        self.camera_mass_kg = float(settings["camera"]["mass_kg"])
        self.custom_jaw_assembly_mass_kg = float(settings["custom_jaw"]["assembly_mass_kg"])

    def point_masses(self, *, include_camera=True, include_custom_jaw=True):
        return self.native_inertials + tuple(
            item for _, category, item in self.payloads
            if (category == "camera" and include_camera) or (category == "jaw" and include_custom_jaw)
        )

    def gravity_torque(self, q_actual_urdf_rad, *, include_camera=True, include_custom_jaw=True):
        transforms, origins, axes = self._kinematics(q_actual_urdf_rad)
        force_per_kg = np.array([0.0, 0.0, -self.gravity_m_s2])
        masses = self.point_masses(include_camera=include_camera, include_custom_jaw=include_custom_jaw)
        torque = np.zeros(5)
        for index, name in enumerate(self.joint_order):
            axis = axes[name] / np.linalg.norm(axes[name])
            for item in masses:
                if item.link not in self._descendant_links[name]:
                    continue
                pose = transforms[item.link]
                com_world = pose[:3, :3] @ item.com_local_m + pose[:3, 3]
                torque[index] += axis @ np.cross(com_world - origins[name], item.mass_kg * force_per_kg)
        if not np.isfinite(torque).all():
            raise GravityModelError("gravity torque is nonfinite")
        return torque

    def evaluate(self, q_actual_urdf_rad):
        q = _vector(q_actual_urdf_rad, 5, "q_actual_urdf_rad")
        torque = self.gravity_torque(q)
        ratios = np.zeros(5)
        pitch = list(self.pitch_indices)
        ratios[pitch] = torque[pitch] / self.calibration_reference_torque_nm[pitch]
        clipped = np.clip(ratios, -self.ratio_clip, self.ratio_clip)
        bias = self.calibration_reference_bias_deg * clipped
        return GravityEvaluation(
            _readonly(q), _readonly(torque), self.tau_ref_nm, _readonly(ratios), _readonly(clipped),
            _readonly(bias), self.static_bias_deg, _readonly(self.static_bias_deg + bias),
            np.abs(ratios) > self.ratio_clip,
        )

    def active_native_inertial_links(self, *, include_custom_jaw=True):
        return tuple(item.link for item in self.native_inertials)

    def camera_world_offset(self, q_actual_urdf_rad):
        transforms, _, _ = self._kinematics(q_actual_urdf_rad)
        camera = next(item for name, _, item in self.payloads if name == "d405_body")
        pose = transforms[camera.link]
        centre = pose[:3, :3] @ camera.com_local_m + pose[:3, 3]
        return centre - transforms[self.tool_reference_link][:3, 3]
