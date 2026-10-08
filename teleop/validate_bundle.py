#!/usr/bin/env python3
"""Offline portable-asset/import/config validation. No serial/network access."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from capture.common import ROOT,ARM,context,fingerprints


def files():
    return sorted(p for p in ROOT.rglob('*') if p.is_file() and not any(
        part in {'.venv','__pycache__','.pytest_cache','build','dist'}
        or part.endswith('.egg-info') for part in p.relative_to(ROOT).parts)
        and p.relative_to(ROOT).parts[0] not in {'data','datasets','runtime_logs'}
        and p.name not in {'MANIFEST.json'})


def validate(check_manifest=True):
    cfg,fk,gravity,mapping,identity=context()
    leader=json.loads((ROOT/identity['leader_calibration']).read_text())
    follower=json.loads(cfg.motor_calibration.read_text())
    assert set(leader)==set(follower)=={*ARM,'gripper'}
    assert leader['gripper']['range_max']-leader['gripper']['range_min']==529
    assert np.allclose(mapping.urdf_degrees_to_raw_degrees(cfg.start_urdf_deg),cfg.start_raw_deg)
    assert np.allclose(mapping.raw_degrees_to_urdf_degrees(cfg.start_raw_deg),cfg.start_urdf_deg)
    assert np.isfinite(fk.forward_kinematics(np.deg2rad(cfg.start_urdf_deg))).all()
    assert np.isfinite(gravity.evaluate(np.deg2rad(cfg.start_urdf_deg)).total_support_bias_deg).all()
    assert mapping.gripper_raw_from_width(.441305)==1000 and mapping.gripper_raw_from_width(0)==4000
    manifest_path=ROOT/'MANIFEST.json'
    if check_manifest and manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        for name,expected in manifest['sha256'].items():
            path=(ROOT/name).resolve()
            assert path.is_relative_to(ROOT),name
            assert hashlib.sha256(path.read_bytes()).hexdigest()==expected,f'Changed/missing file: {name}'
    meshes={m.get('filename') for m in fk.geometry.robot.findall('.//mesh')}
    return {'status':'PASS','hardware_access':0,'network_access':0,'unique_mesh_files':len(meshes),
            'fingerprints':fingerprints(),'follower_serial':identity['follower_serial'],
            'leader_serial':identity['leader_serial'],'gripper_raw':[1000,4000],
            'pid':cfg.deployment['motor']['pid'],'k_ext':cfg.k_ext,
            'gravity_support_scale':identity['gravity_support_scale']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-manifest',action='store_true')
    args=parser.parse_args()
    report=validate(check_manifest=not args.write_manifest)
    if args.write_manifest:
        record={'schema':1,'sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files()}}
        (ROOT/'MANIFEST.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
