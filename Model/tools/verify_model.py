#!/usr/bin/env python3
"""Offline validation and preview of the single-input SO-101 gripper."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np

BASE = Path(__file__).resolve().parents[1]
URDF = BASE / 'urdf/so_arm_with_gopro_final.urdf'
FINGERS = ('soft_gripper_finger', 'soft_gripper_finger_1')
HOLDER = 'rb9_01_062_070_camera_holder_follower___camera'


def transform(origin):
    t = np.eye(4)
    if origin is None:
        return t
    t[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
    r, p, y = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')
    cr, cp, cy = np.cos([r, p, y])
    sr, sp, sy = np.sin([r, p, y])
    t[:3, :3] = [[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                 [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                 [-sp, cp*sr, cp*cr]]
    return t


def read_stl(path):
    data = Path(path).read_bytes()
    count = struct.unpack_from('<I', data, 80)[0]
    assert len(data) == 84 + 50 * count, f'Invalid binary STL: {path}'
    dtype = np.dtype([('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')])
    triangles = np.frombuffer(data, dtype=dtype, offset=84, count=count)['vertices'].astype(float)
    assert np.isfinite(triangles).all(), path
    return triangles


def forward(robot, q):
    links = {link.get('name'): link for link in robot.findall('link')}
    joints = {joint.get('name'): joint for joint in robot.findall('joint')}
    assert len(links) == len(robot.findall('link'))
    assert len(joints) == len(robot.findall('joint'))
    children = [j.find('child').get('link') for j in joints.values()]
    assert len(set(children)) == len(children), 'Multiple parents'
    roots = set(links) - set(children)
    assert len(roots) == 1, f'Invalid roots: {roots}'
    poses, values = {next(iter(roots)): np.eye(4)}, {}

    def joint_value(name, visiting=None):
        if name in values:
            return values[name]
        visiting = set() if visiting is None else visiting
        assert name not in visiting, 'Mimic cycle'
        visiting.add(name)
        mimic = joints[name].find('mimic')
        value = q if name == 'gripper' else 0.0
        if mimic is not None:
            value = float(mimic.get('multiplier', '1')) * joint_value(mimic.get('joint'), visiting) + float(mimic.get('offset', '0'))
        values[name] = value
        return value

    pending = dict(joints)
    while pending:
        progressed = False
        for name, joint in list(pending.items()):
            parent, child = joint.find('parent').get('link'), joint.find('child').get('link')
            assert parent in links and child in links
            if parent not in poses:
                continue
            value, motion = joint_value(name), np.eye(4)
            kind = joint.get('type')
            if kind != 'fixed':
                axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
                assert np.isclose(np.linalg.norm(axis), 1)
                limit = joint.find('limit')
                if limit is not None and kind != 'continuous':
                    assert float(limit.get('lower')) - 1e-12 <= value <= float(limit.get('upper')) + 1e-12
                if kind == 'prismatic':
                    motion[:3, 3] = axis * value
                elif kind in ('revolute', 'continuous'):
                    x, y, z = axis
                    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
                    motion[:3, :3] = np.eye(3) + np.sin(value)*skew + (1-np.cos(value))*(skew @ skew)
                else:
                    raise AssertionError(f'Unsupported joint: {kind}')
            poses[child] = poses[parent] @ transform(joint.find('origin')) @ motion
            del pending[name]
            progressed = True
        assert progressed, 'Disconnected tree or cycle'
    assert set(poses) == set(links)
    return poses, values


def triangles_at(robot, poses, reference='root'):
    inverse = np.linalg.inv(poses[reference])
    for link in robot.findall('link'):
        for visual in link.findall('visual'):
            mesh = visual.find('geometry/mesh')
            if mesh is None:
                continue
            matrix = inverse @ poses[link.get('name')] @ transform(visual.find('origin'))
            vertices = read_stl(URDF.parent / mesh.get('filename'))
            vertices *= np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
            yield link.get('name'), vertices @ matrix[:3, :3].T + matrix[:3, 3]


def fingerprint(element):
    return (element.tag, tuple(sorted(element.attrib.items())), tuple(fingerprint(child) for child in element))


def draw(robot, upper):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    descendants = {'root'}
    for _ in robot.findall('joint'):
        for joint in robot.findall('joint'):
            if joint.find('parent').get('link') in descendants:
                descendants.add(joint.find('child').get('link'))

    def add(ax, q, full=False):
        poses, _ = forward(robot, q)
        bounds = []
        for name, tri in triangles_at(robot, poses, 'base_link' if full else 'root'):
            if not full and name not in descendants:
                continue
            tri = tri * 1000
            color = '#eeaa44' if name == HOLDER else '#657181'
            if name in FINGERS:
                color = '#168b9d'
            ax.add_collection3d(Poly3DCollection(tri, linewidths=0, facecolor=color, edgecolor='none'))
            bounds.extend([tri.min((0, 1)), tri.max((0, 1))])
        lo, hi = np.min(bounds, axis=0)-10, np.max(bounds, axis=0)+10
        if not full:
            lo, hi = np.array([-90, -130, -140]), np.array([90, 45, 45])
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]),
               xlabel='X (mm)', ylabel='Y (mm)', zlabel='Z (mm)')
        ax.set_box_aspect(hi-lo)
        ax.view_init(elev=18 if not full else 23, azim=-65)

    fig = plt.figure(figsize=(16, 6), facecolor='white')
    for index, (label, q) in enumerate([('OPEN', 0), ('HALF', upper/2), ('CLOSED', upper)]):
        ax = fig.add_subplot(1, 3, index+1, projection='3d')
        add(ax, q)
        ax.set_title(f'{label}\ngripper = {q:.6f} rad')
    fig.suptitle('NEW GRIPPER: one motor joint drives both fingers; camera holder remains fixed')
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(BASE / 'verification/open_half_closed.png', dpi=160)
    plt.close(fig)
    fig = plt.figure(figsize=(10, 8), facecolor='white')
    ax = fig.add_subplot(111, projection='3d')
    add(ax, 0, full=True)
    ax.set_title('Existing SO-101 arm + NEW GRIPPER\nOriginal arm joints at zero; gripper open')
    fig.tight_layout()
    fig.savefig(BASE / 'verification/assembled_robot.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((BASE / 'verification/manifest.json').read_text())
    for relative, expected in manifest['packaged_files_sha256'].items():
        assert hashlib.sha256((BASE / relative).read_bytes()).hexdigest() == expected, relative
    robot = ET.parse(URDF).getroot()
    for joint in robot.findall('joint'):
        assert fingerprint(joint) == fingerprint(ET.fromstring(manifest['baseline_joints'][joint.get('name')])), joint.get('name')
    assert len(robot.findall('joint')) == len(manifest['baseline_joints'])
    for name, original in manifest['baseline_unchanged_links'].items():
        assert fingerprint(robot.find(f"link[@name='{name}']")) == fingerprint(ET.fromstring(original)), name
    for relative, original in manifest['source_assets'].items():
        assert hashlib.sha256((URDF.parent / relative).read_bytes()).hexdigest() == original['sha256'], relative
    paths = {mesh.get('filename') for mesh in robot.findall('.//mesh')}
    for filename in paths:
        path = URDF.parent / filename
        assert not Path(filename).is_absolute() and '://' not in filename
        assert path.resolve().is_relative_to(BASE.resolve()) and path.is_file()
        read_stl(path)
    independent = [j.get('name') for j in robot.findall('joint') if j.get('type') != 'fixed' and j.find('mimic') is None]
    assert set(independent) == {'shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper'}
    for name in ('slider_1', 'slider_2'):
        mimic = robot.find(f"joint[@name='{name}']/mimic")
        assert mimic.attrib == {'joint': 'gripper', 'multiplier': '-0.0072', 'offset': '0'}
    upper = float(robot.find("joint[@name='gripper']/limit").get('upper'))
    poses_closed, _ = forward(robot, upper)
    closed_bounds = {name: np.array([tri.min((0, 1)), tri.max((0, 1))])
                     for name, tri in triangles_at(robot, poses_closed) if name in (*FINGERS, HOLDER)}
    for name, expected in manifest['closed_geometry_bounds_root_m'].items():
        np.testing.assert_allclose(closed_bounds[name], expected, atol=2e-8, rtol=0)
    # Sample the ACTUAL finger meshes, not just the inherited link origins.
    # Geometry was aligned to CAD's closed pose at the previous motor limit.
    closed_root = np.linalg.inv(poses_closed['root'])
    closed_points = {name: (closed_root @ poses_closed[name])[:3, 3] for name in FINGERS}
    gaps, rows, holder_pose = [], [], None
    for q in np.linspace(0, upper, 101):
        poses, values = forward(robot, float(q))
        root_inv = np.linalg.inv(poses['root'])
        holder = root_inv @ poses[HOLDER]
        if holder_pose is None:
            holder_pose = holder
        np.testing.assert_array_equal(holder, holder_pose)
        shift = {name: (root_inv @ poses[name])[:3, 3] - closed_points[name] for name in FINGERS}
        for name in FINGERS:
            np.testing.assert_allclose(np.linalg.norm(shift[name]), 0.0072*(upper-q), atol=1e-12)
        # Source left finger is on negative root-X; right finger on positive X.
        gap = float(closed_bounds[FINGERS[1]][0, 0] + shift[FINGERS[1]][0]
                    - closed_bounds[FINGERS[0]][1, 0] - shift[FINGERS[0]][0])
        assert gap >= 0, 'New finger meshes overlap along their closing axis'
        gaps.append(gap)
        rows.append({'gripper_rad': float(q), 'slider_1_m': values['slider_1'],
                     'slider_2_m': values['slider_2'], 'finger_mesh_x_gap_m': gap})
    assert np.all(np.diff(gaps) < 0)
    for row in reversed(rows):
        _, values = forward(robot, row['gripper_rad'])
        assert values['slider_1'] == row['slider_1_m'] and values['slider_2'] == row['slider_2_m']
    report = {'status': 'PASS', 'links': len(robot.findall('link')), 'joints': len(robot.findall('joint')),
              'referenced_mesh_files': len(paths), 'independent_joints': independent,
              'all_previous_joint_axes_origins_limits_and_mimics_preserved': True,
              'closed_finger_geometry_matches_new_CAD': True,
              'only_jaw_assembly_changed': True,
              'camera_holder_and_all_non_jaw_links_and_meshes_preserved': True,
              'symmetric_monotonic_finger_motion': True, 'camera_holder_stationary': True,
              'all_mesh_paths_self_contained_relative': True,
              'closing_samples': len(rows), 'opening_samples': len(rows),
              'finger_travel_each_mm': 0.0072*upper*1000,
              'finger_mesh_x_gap_mm_open_closed': [gaps[0]*1000, gaps[-1]*1000],
              'hardware_or_contact_simulation_tested': False,
              'mass_inertia_measured': False, 'samples': [rows[0], rows[50], rows[-1]]}
    (BASE / 'verification/result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: val for k, val in report.items() if k != 'samples'}, indent=2))
    if args.preview:
        draw(robot, upper)


if __name__ == '__main__':
    main()
