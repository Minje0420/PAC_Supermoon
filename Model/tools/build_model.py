#!/usr/bin/env python3
"""Replace only the jaws in the existing, patched SO-101 model."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import struct
import xml.etree.ElementTree as ET

import numpy as np

from verify_model import forward, read_stl, transform


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def baked_mesh(source, destination, matrix):
    triangles = read_stl(source)
    triangles = triangles @ matrix[:3, :3].T + matrix[:3, 3]
    normals = np.cross(triangles[:, 1] - triangles[:, 0],
                       triangles[:, 2] - triangles[:, 0])
    length = np.linalg.norm(normals, axis=1)
    normals[length > 0] /= length[length > 0, None]
    dtype = np.dtype([('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)),
                      ('attribute', '<u2')])
    records = np.zeros(len(triangles), dtype=dtype)
    records['normal'], records['vertices'] = normals, triangles
    destination.write_bytes(b'SO101 frame-aligned NEW GRIPPER mesh'.ljust(80, b'\0') +
                            struct.pack('<I', len(records)) + records.tobytes())


def replace_shape(target_link, source_link, old_pose, cad_pose, cad_dir, mesh_dir, filename):
    old_visual = target_link.find('visual')
    source_visual = source_link.find('visual')
    # Bake changed CAD coordinates into the OLD visual frame. Joint origins,
    # axes, names, link frames and the existing mimic relations stay unchanged.
    frame = np.linalg.inv(old_pose) @ cad_pose
    matrix = (np.linalg.inv(transform(old_visual.find('origin'))) @ frame @
              transform(source_visual.find('origin')))
    raw_path = cad_dir / 'meshes' / Path(source_visual.find('geometry/mesh').get('filename')).name
    baked_mesh(raw_path, mesh_dir / filename, matrix)
    old_visual.find('geometry/mesh').set('filename', 'meshes/' + filename)
    old_material = old_visual.find('material')
    if old_material is not None:
        old_visual.remove(old_material)
    old_visual.append(copy.deepcopy(source_visual.find('material')))
    for collision in target_link.findall('collision'):
        target_link.remove(collision)
    collision = ET.SubElement(target_link, 'collision')
    collision.append(copy.deepcopy(old_visual.find('origin')))
    collision.append(copy.deepcopy(old_visual.find('geometry')))
    # Carry the new CAD inertial in its transformed frame, using the same mass
    # units/convention as the supplied CAD and previous gripper model.
    inertial = target_link.find('inertial')
    if inertial is not None:
        target_link.remove(inertial)
    inertial = copy.deepcopy(source_link.find('inertial'))
    source_origin = transform(inertial.find('origin'))
    inertial_pose = frame @ source_origin
    origin = inertial.find('origin')
    origin.set('xyz', ' '.join(f'{x:.17g}' for x in inertial_pose[:3, 3]))
    origin.set('rpy', '0 0 0')
    attributes = inertial.find('inertia').attrib
    inertia = np.array([[float(attributes['ixx']), float(attributes['ixy']), float(attributes['ixz'])],
                        [float(attributes['ixy']), float(attributes['iyy']), float(attributes['iyz'])],
                        [float(attributes['ixz']), float(attributes['iyz']), float(attributes['izz'])]])
    rotation = inertial_pose[:3, :3]
    inertia = rotation @ inertia @ rotation.T
    for key, row, col in [('ixx', 0, 0), ('ixy', 0, 1), ('ixz', 0, 2),
                          ('iyy', 1, 1), ('iyz', 1, 2), ('izz', 2, 2)]:
        inertial.find('inertia').set(key, f'{inertia[row, col]:.17g}')
    target_link.insert(0, inertial)
    return {'source_link': source_link.get('name'),
            'target_link': target_link.get('name'), 'mesh': filename,
            'cad_mesh_to_old_visual': matrix.tolist(),
            'cad_mesh_sha256': digest(raw_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--cad', type=Path, required=True)
    parser.add_argument('--rebuild-generated', action='store_true')
    args = parser.parse_args()
    package = Path(__file__).resolve().parents[1]
    output = package / 'urdf/so_arm_with_gopro_final.urdf'
    if output.exists():
        if not args.rebuild_generated:
            raise SystemExit('Output URDF already exists; refusing to overwrite it.')
        previous = json.loads((package / 'verification/manifest.json').read_text())
        for relative, expected in previous['packaged_files_sha256'].items():
            assert digest(package / relative) == expected, f'User-modified file: {relative}'
    output.parent.mkdir(parents=True, exist_ok=True)
    mesh_dir = output.parent / 'meshes'
    mesh_dir.mkdir(exist_ok=True)
    verification = package / 'verification'
    verification.mkdir(exist_ok=True)
    baseline = ET.parse(args.baseline).getroot()
    robot = copy.deepcopy(baseline)
    cad_file = args.cad / 'urdf/main_end_effector.urdf'
    cad = ET.parse(cad_file).getroot()
    upper = float(robot.find("joint[@name='gripper']/limit").get('upper'))
    old_poses, _ = forward(robot, upper)
    root_inv = np.linalg.inv(old_poses['root'])
    old_poses = {name: root_inv @ pose for name, pose in old_poses.items()}
    cad_poses, _ = forward(cad, 0)
    old_links = {link.get('name'): link for link in robot.findall('link')}
    cad_links = {link.get('name'): link for link in cad.findall('link')}
    mapping = []
    for target, source, filename in [
        ('soft_gripper_finger', 'm_jxb2_130102_e_1_solid2', 'new_gripper_finger_left_so101_aligned.stl'),
        ('soft_gripper_finger_1', 'm_jxb2_130102_e_1_solid2_1', 'new_gripper_finger_right_so101_aligned.stl'),
    ]:
        mapping.append(replace_shape(old_links[target], cad_links[source], old_poses[target],
                                     cad_poses[source], args.cad, mesh_dir, filename))
    # The CAD fingers replace the previous clamp + soft finger assemblies.
    # Keep their old attachment frames for compatibility, but no phantom mesh
    # or mass for the removed clamps.
    for name in ('rb9_01_062_020_clamp', 'rb9_01_062_020_clamp_1'):
        link = old_links[name]
        for element in list(link):
            link.remove(element)
    mesh_paths = sorted({mesh.get('filename') for mesh in robot.findall('.//mesh')})
    source_assets = {}
    generated_paths = {'meshes/' + entry['mesh'] for entry in mapping}
    for relative in mesh_paths:
        destination = output.parent / relative
        if relative in generated_paths:
            assert destination.is_file(), destination
            continue
        source = args.baseline.parent / relative
        assert source.is_file(), source
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        source_assets[relative] = {'sha256': digest(source),
                                  'source': 'github_baseline'}
    # Every old joint is retained EXACTLY, including corrected motor parenting,
    # both negative rack-pitch mimic multipliers and wrist attachment offset.
    ET.indent(robot, space='  ')
    ET.ElementTree(robot).write(output, encoding='utf-8', xml_declaration=True)
    manifest = {
        'schema': 1, 'baseline_urdf_sha256': digest(args.baseline),
        'cad_urdf_sha256': digest(cad_file),
        'urdf': 'urdf/so_arm_with_gopro_final.urdf',
        'baseline_joints': {j.get('name'): ET.tostring(j, encoding='unicode').strip() for j in baseline.findall('joint')},
        'baseline_unchanged_links': {l.get('name'): ET.tostring(l, encoding='unicode').strip()
                                   for l in baseline.findall('link') if l.get('name') not in (
                                       'soft_gripper_finger', 'soft_gripper_finger_1',
                                       'rb9_01_062_020_clamp', 'rb9_01_062_020_clamp_1')},
        'github_reference': {
            'repository': 'https://github.com/Minje0420/PAC_Supermoon',
            'branch': 'codex/add-so101-final-effector',
            'commit': '6b223b031b23dd2fb2a249ee8852b09ab088db4d',
            'urdf': 'final_effector/urdf/so_arm_with_gopro_final.urdf'},
        'only_jaw_assembly_changed': True,
        'camera_holder_frame_and_mesh_preserved': True,
        'racks_frame_gears_servos_and_arm_meshes_preserved': True,
        'source_assets': source_assets, 'changed_geometry': mapping,
        'cad_closed_at_previous_gripper_upper_limit': True,
        'gripper_limits_rad': [0, upper], 'rack_pitch_m_per_rad': -0.0072,
        'hardware_endpoint_profile_modified': False,
        'mass_units': 'Inherited from supplied CAD; not measured or validated.',
        'packaged_files_sha256': {str(p.relative_to(package)): digest(p)
                                    for p in sorted(output.parent.rglob('*')) if p.is_file()},
        'closed_geometry_bounds_root_m': {},
    }
    for entry in mapping:
        link = cad_links[entry['source_link']]
        visual = link.find('visual')
        path = args.cad / 'meshes' / Path(visual.find('geometry/mesh').get('filename')).name
        triangles = read_stl(path)
        matrix = cad_poses[link.get('name')] @ transform(visual.find('origin'))
        points = triangles @ matrix[:3, :3].T + matrix[:3, 3]
        manifest['closed_geometry_bounds_root_m'][entry['target_link']] = [points.min((0, 1)).tolist(), points.max((0, 1)).tolist()]
    (verification / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Created {output}; {len(mesh_paths)} self-contained mesh files.')


if __name__ == '__main__':
    main()
