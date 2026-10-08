"""Offline geometry only: mimic-aware FK and explicit, approximate tool estimates."""
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np

from .gravity_compensation import _axis_rotation, _transform, _xyz

JAW_LINKS = ("soft_gripper_finger", "soft_gripper_finger_1")
HOLDER_LINK = "rb9_01_062_070_camera_holder_follower___camera"


class EffectorGeometry:
    def __init__(self, urdf_path):
        self.path = Path(urdf_path).resolve()
        self.robot = ET.parse(self.path).getroot()
        self.links = {e.get("name"): e for e in self.robot.findall("link")}
        self.joints = {e.get("name"): e for e in self.robot.findall("joint")}
        roots = set(self.links) - {e.find("child").get("link") for e in self.joints.values()}
        if len(roots) != 1:
            raise ValueError("URDF must have exactly one root")
        self.root_link = roots.pop()

    def forward(self, positions=None):
        positions = {} if positions is None else positions
        values = {}

        def value(name, visiting=()):
            if name in visiting:
                raise ValueError("cyclic mimic joint")
            if name not in values:
                mimic = self.joints[name].find("mimic")
                values[name] = float(positions.get(name, 0.0)) if mimic is None else (
                    float(mimic.get("multiplier", "1")) * value(mimic.get("joint"), (*visiting, name))
                    + float(mimic.get("offset", "0"))
                )
            return values[name]

        poses = {self.root_link: np.eye(4)}
        pending = dict(self.joints)
        while pending:
            count = len(pending)
            for name, joint in tuple(pending.items()):
                parent = joint.find("parent").get("link")
                if parent not in poses:
                    continue
                origin = joint.find("origin")
                motion = np.eye(4)
                axis = _xyz(joint.find("axis"), "xyz", "0 0 1")
                kind = joint.get("type")
                if kind in ("revolute", "continuous"):
                    motion[:3, :3] = _axis_rotation(axis, value(name))
                elif kind == "prismatic":
                    motion[:3, 3] = axis * value(name)
                elif kind != "fixed":
                    raise ValueError(f"unsupported joint type: {kind}")
                poses[joint.find("child").get("link")] = poses[parent] @ _transform(
                    _xyz(origin, "xyz"), _xyz(origin, "rpy")
                ) @ motion
                del pending[name]
            if len(pending) == count:
                raise ValueError("URDF joint tree is disconnected or cyclic")
        return poses

    def triangles(self, link, poses, frame="root"):
        visual = self.links[link].find("visual")
        mesh = visual.find("geometry/mesh")
        data = (self.path.parent / mesh.get("filename")).read_bytes()
        count = struct.unpack_from("<I", data, 80)[0]
        if len(data) != 84 + 50 * count:
            raise ValueError("expected validated binary STL")
        dtype = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
        triangles = np.frombuffer(data, dtype=dtype, offset=84, count=count)["vertices"].astype(float)
        triangles *= np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
        origin = visual.find("origin")
        transform = np.linalg.inv(poses[frame]) @ poses[link] @ _transform(
            _xyz(origin, "xyz"), _xyz(origin, "rpy")
        )
        return triangles @ transform[:3, :3].T + transform[:3, 3]


def estimate_effector(urdf_path, plastic_mass_kg=0.036, jaw_total_mass_kg=0.050, camera_depth_m=0.023,
                      *, camera_mount_side="front", tcp_backoff_m=0.020):
    """Estimate contact-centre TCP and mounting-plane/body centre, NOT hand-eye calibration.

    Jaw mass split: equal left/right; 36g PETG uses CAD volume centroid, remaining
    14g is approximated at the two contact pads. Holder body centre uses the
    rectangular mounting-plane envelope. Camera-side assumption is explicit.
    """
    if not 0 < plastic_mass_kg <= jaw_total_mass_kg:
        raise ValueError("plastic mass must be positive and no greater than total jaw mass")
    if camera_mount_side not in {"front", "rear"}:
        raise ValueError("camera_mount_side must be front or rear")
    if not np.isfinite(tcp_backoff_m) or tcp_backoff_m < 0:
        raise ValueError("TCP backoff must be finite and nonnegative")
    geometry = EffectorGeometry(urdf_path)
    upper = float(geometry.joints["gripper"].find("limit").get("upper"))
    poses = geometry.forward({"gripper": upper})
    root_inv = np.linalg.inv(poses["root"])
    contacts, centres, jaw_details = [], [], []
    for index, name in enumerate(JAW_LINKS):
        tri = geometry.triangles(name, poses)
        centroids = tri.mean(axis=1)
        area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
        face_x = tri[:, :, 0].max() if index == 0 else tri[:, :, 0].min()
        z_min, z_max = tri[:, :, 2].min(), tri[:, :, 2].max()
        mask = (np.max(np.abs(tri[:, :, 0] - face_x), axis=1) < 1e-5) & (
            centroids[:, 2] < z_min + 0.2 * (z_max - z_min)
        ) & (area > 1e-12)
        if not mask.any():
            raise ValueError(f"no planar tip contact surface found for {name}")
        contact = np.average(centroids[mask], axis=0, weights=area[mask])
        com_origin = geometry.links[name].find("inertial/origin")
        plastic_com = (root_inv @ poses[name] @ np.r_[_xyz(com_origin, "xyz"), 1.0])[:3]
        combined = (plastic_mass_kg * plastic_com + (jaw_total_mass_kg - plastic_mass_kg) * contact) / jaw_total_mass_kg
        contacts.append(contact)
        centres.append(combined)
        jaw_details.append({"link": name, "contact_root_m": contact.tolist(), "plastic_com_root_m": plastic_com.tolist(),
                            "padded_com_root_m": combined.tolist(), "mass_kg": jaw_total_mass_kg / 2})

    holder = geometry.triangles(HOLDER_LINK, poses)
    cross = np.cross(holder[:, 1] - holder[:, 0], holder[:, 2] - holder[:, 0])
    areas = np.linalg.norm(cross, axis=1) / 2
    normals = cross / np.maximum(2 * areas[:, None], 1e-20)
    def mounting_plane(side):
        # Select the actual front/rear surface, including the holder thickness.
        # Front points toward the jaws (-root Z), rear points away (+root Z).
        sign = -1 if side == "front" else 1
        candidates = (sign * normals[:, 2] > 0.6) & (sign * normals[:, 1] < -0.1) & (areas > 1e-10)
        if not candidates.any():
            raise ValueError(f"no {side} camera mounting plane found")
        seed = np.argmax(np.where(candidates, areas, 0))
        normal = normals[seed]
        distance = holder[seed].mean(axis=0) @ normal
        plane = (normals @ normal > 0.9999) & (np.abs(holder.mean(axis=1) @ normal - distance) < 1e-5)
        points = holder[plane].reshape(-1, 3)
        right = np.array([1.0, 0.0, 0.0])
        right -= normal * (right @ normal)
        right /= np.linalg.norm(right)
        up = np.cross(normal, right)
        basis = np.column_stack((right, up, normal))
        projected = points @ basis
        mount = basis @ ((projected.min(axis=0) + projected.max(axis=0)) / 2)
        return mount, normal, basis

    mount, normal, basis = mounting_plane(camera_mount_side)
    camera_com = mount + normal * camera_depth_m / 2
    other_mount, other_normal, _ = mounting_plane("rear" if camera_mount_side == "front" else "front")
    contact_centre = np.mean(contacts, axis=0)
    # root -Z points towards the jaw tip. Retreating toward wrist is +root Z.
    tcp_offset = np.array([0.0, 0.0, tcp_backoff_m])
    tcp = contact_centre + tcp_offset
    return {
        "tcp_root_m": tcp.tolist(), "jaw_pair_com_root_m": np.mean(centres, axis=0).tolist(),
        "contact_centre_root_m": contact_centre.tolist(), "tcp_offset_root_m": tcp_offset.tolist(),
        "tcp_backoff_m": tcp_backoff_m, "camera_mount_side": camera_mount_side,
        "jaws": jaw_details, "camera_mount_root_m": mount.tolist(), "camera_body_com_root_m": camera_com.tolist(),
        "camera_body_com_tcp_m": (camera_com - tcp).tolist(), "camera_mount_normal_root": normal.tolist(),
        "camera_other_side_com_root_m": (other_mount + other_normal * camera_depth_m / 2).tolist(),
        "camera_mount_basis_root": basis.tolist(),
        "assumptions": ["D405 42x42x23mm; 60g includes nominal USB cap, excludes cable",
                        f"User mounting side: {camera_mount_side}; body extends from that holder surface along its outward normal",
                        "Body geometric centre approximates centre of mass; no lens/optical extrinsics inferred",
                        "Equal 25g jaws: 18g PETG plus 7g pad/attachments on each contact surface",
                        f"TCP is contact centre plus {tcp_backoff_m*1000:g}mm toward wrist (+root Z); no pad thickness known"],
    }
