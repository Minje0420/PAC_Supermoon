#!/usr/bin/env python3
"""Offline URDF/mesh/kinematics verification; requires NumPy.

Run with --preview to also render open/half/closed poses (Matplotlib needed).
This evaluates URDF mimic kinematics, not hardware or contact dynamics.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np

BASE = Path(__file__).resolve().parent
URDF = BASE / 'urdf/so_arm_with_gopro_final.urdf'
OLD_MESH = 'meshes/camera_holder_405_so101_aligned.stl'
NEW_MESH = 'meshes/camera_holder_405_final_so101_aligned.stl'
HOLDER = 'rb9_01_062_070_camera_holder_follower___camera'
FINGERS = ('soft_gripper_finger', 'soft_gripper_finger_1')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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


def points_tf(points, t):
    return points @ t[:3, :3].T + t[:3, 3]


def read_stl(path):
    data = Path(path).read_bytes()
    count = struct.unpack_from('<I', data, 80)[0]
    assert len(data) == 84 + 50 * count, f'Invalid binary STL: {path}'
    dtype = np.dtype([('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)),
                      ('attribute', '<u2')])
    records = np.frombuffer(data, dtype=dtype, offset=84, count=count)
    vertices = records['vertices'].astype(float)
    assert np.isfinite(vertices).all(), f'Non-finite vertices: {path}'
    return vertices


def forward(robot, q):
    links = {e.get('name'): e for e in robot.findall('link')}
    joints = {e.get('name'): e for e in robot.findall('joint')}
    children = [j.find('child').get('link') for j in joints.values()]
    assert len(set(children)) == len(children), 'Multiple parents'
    roots = set(links) - set(children)
    assert len(roots) == 1, f'Invalid roots: {roots}'
    poses = {next(iter(roots)): np.eye(4)}
    values = {}

    def joint_value(name, visiting=None):
        if name in values:
            return values[name]
        visiting = set() if visiting is None else visiting
        assert name not in visiting, 'Mimic cycle'
        visiting.add(name)
        mimic = joints[name].find('mimic')
        value = q if name == 'gripper' else 0.0
        if mimic is not None:
            value = (float(mimic.get('multiplier', '1')) *
                     joint_value(mimic.get('joint'), visiting) +
                     float(mimic.get('offset', '0')))
        values[name] = value
        return value

    pending = dict(joints)
    while pending:
        progressed = False
        for name, joint in list(pending.items()):
            parent = joint.find('parent').get('link')
            child = joint.find('child').get('link')
            assert parent in links and child in links
            if parent not in poses:
                continue
            value = joint_value(name)
            motion = np.eye(4)
            kind = joint.get('type')
            if kind != 'fixed':
                axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
                assert np.isclose(np.linalg.norm(axis), 1)
                limit = joint.find('limit')
                if limit is not None and kind != 'continuous':
                    assert float(limit.get('lower')) - 1e-12 <= value
                    assert value <= float(limit.get('upper')) + 1e-12
                if kind == 'prismatic':
                    motion[:3, 3] = axis * value
                elif kind in ('revolute', 'continuous'):
                    x, y, z = axis
                    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
                    motion[:3, :3] = (np.eye(3) + np.sin(value)*skew +
                                      (1-np.cos(value))*(skew @ skew))
                else:
                    raise AssertionError(f'Unsupported joint: {kind}')
            poses[child] = poses[parent] @ transform(joint.find('origin')) @ motion
            del pending[name]
            progressed = True
        assert progressed, 'Disconnected tree or joint cycle'
    assert set(poses) == set(links)
    return poses, values


def visual_triangles(robot, poses, reference='root'):
    reference_inv = np.linalg.inv(poses[reference])
    for link in robot.findall('link'):
        name = link.get('name')
        for visual in link.findall('visual'):
            mesh = visual.find('geometry/mesh')
            if mesh is None:
                continue
            t = reference_inv @ poses[name] @ transform(visual.find('origin'))
            vertices = read_stl(URDF.parent / mesh.get('filename'))
            vertices *= np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
            yield name, points_tf(vertices, t)


def render(robot, upper):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(15, 6), facecolor='white')
    root_descendants = {'root'}
    for _ in robot.findall('joint'):
        for joint in robot.findall('joint'):
            if joint.find('parent').get('link') in root_descendants:
                root_descendants.add(joint.find('child').get('link'))
    for index, (label, q) in enumerate([('OPEN', 0), ('HALF', upper/2),
                                       ('CLOSED LIMIT', upper)]):
        ax = fig.add_subplot(1, 3, index+1, projection='3d')
        poses, _ = forward(robot, q)
        for name, triangles in visual_triangles(robot, poses):
            if name not in root_descendants:
                continue
            color = '#f4a340' if name == HOLDER else '#606b79'
            if name in FINGERS:
                color = '#268f94'
            collection = Poly3DCollection(triangles*1000, linewidths=0,
                                          facecolor=color, edgecolor='none')
            ax.add_collection3d(collection)
        ax.set(xlim=(-85, 85), ylim=(-135, 45), zlim=(-195, 55),
               xlabel='root X (mm)', ylabel='root Y (mm)', zlabel='root Z (mm)')
        ax.set_box_aspect((170, 180, 250))
        ax.view_init(elev=18, azim=-65)
        ax.set_title(f'{label}\ngripper = {q:.6f} rad')
    fig.suptitle('SO-101 original kinematics + final 405 camera holder (orange)')
    fig.tight_layout()
    fig.savefig(BASE / 'verification/open_half_closed.png', dpi=160)
    plt.close(fig)

    fig = plt.figure(figsize=(10, 8), facecolor='white')
    ax = fig.add_subplot(111, projection='3d')
    poses, _ = forward(robot, 0)
    bounds = []
    for name, triangles in visual_triangles(robot, poses, reference='base_link'):
        triangles = triangles * 1000
        color = '#f4a340' if name == HOLDER else '#606b79'
        if name in FINGERS:
            color = '#268f94'
        ax.add_collection3d(Poly3DCollection(triangles, linewidths=0,
                                              facecolor=color, edgecolor='none'))
        bounds.extend([triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))])
    lo = np.min(bounds, axis=0) - 20
    hi = np.max(bounds, axis=0) + 20
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]),
           xlabel='base X (mm)', ylabel='base Y (mm)', zlabel='base Z (mm)')
    ax.set_box_aspect(hi-lo)
    ax.view_init(elev=23, azim=-65)
    ax.set_title('Complete SO-101 with final 405 holder\nOriginal joints at zero; gripper open')
    fig.tight_layout()
    fig.savefig(BASE / 'verification/assembled_robot.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((BASE / 'verification/manifest.json').read_text())
    restored = URDF.read_bytes().replace(NEW_MESH.encode(), OLD_MESH.encode())
    assert hashlib.sha256(restored).hexdigest() == manifest['baseline_urdf_sha256']
    for relative, expected in manifest['packaged_files_sha256'].items():
        assert sha256(BASE / relative) == expected, f'Changed file: {relative}'
    robot = ET.parse(URDF).getroot()
    baseline = ET.fromstring(restored)
    mesh_paths = {m.get('filename') for m in robot.findall('.//mesh')}
    for filename in mesh_paths:
        path = URDF.parent / filename
        assert not Path(filename).is_absolute() and '://' not in filename
        assert path.resolve().is_relative_to(BASE.resolve()) and path.is_file()
        read_stl(path)
    upper = float(robot.find("joint[@name='gripper']/limit").get('upper'))
    assert upper == 5.235987755982989
    gap_values = []
    root_holder = None
    zero_centers = None
    records = []
    for q in np.linspace(0, upper, 101):
        poses, values = forward(robot, q)
        old_poses, old_values = forward(baseline, q)
        assert values == old_values
        for name in poses:
            np.testing.assert_array_equal(poses[name], old_poses[name])
        root_inv = np.linalg.inv(poses['root'])
        current_holder = root_inv @ poses[HOLDER]
        if root_holder is None:
            root_holder = current_holder
        np.testing.assert_array_equal(current_holder, root_holder)
        centers = np.array([(root_inv @ poses[n])[:3, 3] for n in FINGERS])
        if zero_centers is None:
            zero_centers = centers
        travel = np.linalg.norm(centers-zero_centers, axis=1)
        np.testing.assert_allclose(travel, 0.0072*q, atol=1e-12)
        # The original CAD angles use rounded 1.5708 / 3.14159 values;
        # allow their sub-micrometre midpoint drift without changing the URDF.
        np.testing.assert_allclose(centers.mean(axis=0), zero_centers.mean(axis=0),
                                   atol=2e-7)
        gap_values.append(abs(centers[0, 0]-centers[1, 0]))
        records.append({'gripper_rad': float(q),
                        'slider_1_m': values['slider_1'],
                        'slider_2_m': values['slider_2'],
                        'finger_frame_x_separation_m': float(gap_values[-1])})
    assert np.all(np.diff(gap_values) < 0), 'Fingers must close monotonically'
    # Reverse sweep verifies the same coupling and limits when opening.
    for row in reversed(records):
        _, values = forward(robot, row['gripper_rad'])
        assert values['slider_1'] == row['slider_1_m']
        assert values['slider_2'] == row['slider_2_m']
    report = {'status': 'PASS', 'links': len(robot.findall('link')),
              'joints': len(robot.findall('joint')),
              'referenced_mesh_files': len(mesh_paths),
              'closing_samples': len(records), 'opening_samples': len(records),
              'all_original_urdf_content_preserved_except_one_mesh_path': True,
              'all_original_packaged_assets_preserved': True,
              'original_link_transforms_equal_at_all_samples': True,
              'holder_stationary_relative_to_root': True,
              'symmetric_monotonic_finger_motion': True,
              'hardware_or_contact_simulation_tested': False,
              'finger_frame_separation_is_not_contact_gap': True,
              'samples': [records[0], records[50], records[-1]]}
    (BASE / 'verification/result.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    if args.preview:
        render(robot, upper)


if __name__ == '__main__':
    main()
