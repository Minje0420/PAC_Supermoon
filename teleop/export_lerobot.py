#!/usr/bin/env python3
"""Offline export of COMPLETE local episodes to the pinned LeRobot format.

Default action = leader's nominal target (deploy applies gravity/feedback once).
Joint and 6D yaw-free TCP schemas are explicitly different; never mix them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from capture.common import ARM
from control.safety import SafetyError


def load_episode(path):
    meta=json.loads((path/'episode.json').read_text())
    if meta['status']!='COMPLETE':return None
    rows=[json.loads(line) for line in (path/'samples.jsonl').read_text().splitlines() if line]
    if not rows or len(rows)!=meta['sample_count']:raise SafetyError(f'Incomplete/corrupt episode {path.name}')
    times=np.asarray([r['monotonic_s'] for r in rows],dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise SafetyError(f'Non-monotonic samples: {path.name}')
    return meta,rows,times


def resample_indices(times,fps,max_gap_s=.5):
    """Previous causal sample on a real-time grid, not one row = one video tick."""
    times=np.asarray(times,dtype=float)
    grid=times[0]+np.arange(int(np.floor((times[-1]-times[0])*fps+1e-9))+1)/fps
    indices=np.searchsorted(times,grid,side='right')-1
    if np.any(grid-times[indices]>max_gap_s):
        raise SafetyError('Recording has a gap >0.5s; do not hide it with repeated training frames')
    return grid,indices


def export(source,out,repo_id,space='ee',action_source='nominal',fps=10,
           dataset_class=None,use_videos=True):
    source,out=Path(source).resolve(),Path(out).resolve()
    if out.exists():raise SafetyError('Output must not exist; previous datasets are preserved')
    session=json.loads((source/'session.json').read_text())
    episodes=[]
    for path in sorted(source.glob('episode_*')):
        if not (path/'episode.json').is_file():continue
        episode=load_episode(path)
        if episode is not None:episodes.append((path,*episode))
    if not episodes:raise SafetyError('No COMPLETE episodes to export (interrupted/discarded excluded)')
    has_rgb=['rgb' in r for _,_,rows,_ in episodes for r in rows]
    if any(has_rgb)!=all(has_rgb):raise SafetyError('Cannot mix missing RGB and RGB samples in one dataset')
    rgb=all(has_rgb)
    names=['x','y','z','roll','pitch','gripper'] if space=='ee' else [*ARM,'gripper']
    features={
        'observation.state':{'dtype':'float32','shape':(6,),'names':names},
        'action':{'dtype':'float32','shape':(6,),'names':names}}
    if rgb:
        shape=tuple(episodes[0][2][0]['rgb_shape'])
        features['observation.images.camera0']={'dtype':'video' if use_videos else 'image',
                                               'shape':shape,'names':['height','width','channels']}
    if dataset_class is None:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        dataset_class=LeRobotDataset
    dataset=dataset_class.create(repo_id=repo_id,fps=fps,root=out,features=features,
                                 robot_type='pac_so101_custom',use_videos=use_videos,
                                 image_writer_threads=2 if rgb else 0)
    sample_count=0
    try:
        for path,meta,rows,times in episodes:
            grid,indices=resample_indices(times,fps)
            for timestamp,index in zip(grid,indices):
                row=rows[int(index)]
                state=np.asarray(row[f'observation_{space}'],dtype=np.float32)
                action=np.asarray(row[f'action_{space}_{action_source}'],dtype=np.float32)
                if state.shape!=(6,) or action.shape!=(6,) or not np.isfinite([state,action]).all():
                    raise SafetyError('Invalid state/action vector')
                frame={'observation.state':state,'action':action,'task':meta['task']}
                if rgb:
                    image_path=(path/row['rgb']).resolve()
                    if not image_path.is_relative_to(path):raise SafetyError('RGB path leaves source episode')
                    frame['observation.images.camera0']=np.asarray(Image.open(image_path).convert('RGB'))
                    if frame['observation.images.camera0'].shape!=shape:raise SafetyError('RGB resolution changed')
                dataset.add_frame(frame);sample_count+=1
            dataset.save_episode()
    finally:
        dataset.finalize()
    schema={'space':space,'action_source':action_source,'fps':fps,'episode_count':len(episodes),
            'sample_count':sample_count,'source_session':source.name,'source_fingerprints':session['fingerprints'],
            'resampling':'previous causal raw sample on real monotonic time; gaps >0.5s rejected',
            'names':names,'units':['m','m','m','rad','rad','dataset_gripper'] if space=='ee' else ['deg']*5+['percent_open'],
            'gripper_range':[0.,.441305] if space=='ee' else [0.,100.],
            'rotation_convention':session['identity']['rotation_convention'],
            'yaw_is_action_dimension':False,'rgb':rgb,
            'nominal_targets_do_not_include_support_bias':action_source=='nominal',
            'hub_upload_performed':False}
    (out/'pac_schema.json').write_text(json.dumps(schema,indent=2)+'\n')
    return schema


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--repo-id',default='local/pac_so101_teleop')
    p.add_argument('--space',choices=['ee','joint'],default='ee')
    p.add_argument('--action-source',choices=['nominal','sent'],default='nominal')
    p.add_argument('--fps',type=int,default=10)
    p.add_argument('--images',action='store_true',help='Use image features instead of encoded video')
    args=p.parse_args(argv)
    if not 1<=args.fps<=30:p.error('fps must be integer 1..30')
    print(json.dumps(export(args.source,args.out,args.repo_id,args.space,args.action_source,
                            args.fps,use_videos=not args.images),indent=2));return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except (SafetyError,RuntimeError) as exc:raise SystemExit(f'STOP: {exc}')
