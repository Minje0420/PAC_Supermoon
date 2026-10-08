"""Portable offline/mocked tests. Never opens motor ports or cameras."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from capture.common import context,leader_target,ee_state,joint_state,resolve_port,ARM
from capture.storage import SessionWriter
from control.safety import SafetyError
import collect
import export_lerobot as exporter


def test_preserved_payload_mapping_and_no_model_dependency():
    cfg,fk,gravity,mapping,identity=context()
    assert cfg.k_ext==.5 and cfg.deployment['motor']['pid']=={'p':64,'i':0,'d':32}
    assert cfg.deployment['remote']=={} and cfg.deployment['model']['local_bundle']=='.'
    assert identity['gravity_support_scale']==1 and identity['provisional_tuning_applied'] is False
    assert mapping.encoder_zero_deg[4]==pytest.approx(7.274695604395606)
    assert mapping.gripper_raw_from_width(.441305)==1000
    assert mapping.gripper_raw_from_width(0)==4000
    pose=fk.forward_kinematics(np.deg2rad(cfg.start_urdf_deg))
    assert pose.shape==(4,4) and np.isfinite(pose).all()
    assert gravity.camera_mass_kg==.06 and gravity.custom_jaw_assembly_mass_kg==.05


def test_pinned_motor_factory_loads_packaged_calibration_without_connecting():
    from control.motor_io import MotorIO
    cfg,_,_,_,_=context()
    motor=MotorIO('/dev/no-hardware',cfg.motor_calibration,cfg.deployment['motor']['pid'])
    bus=motor._build_real_bus()
    assert bus.calibration['gripper'].range_min==1000 and bus.calibration['gripper'].range_max==4000
    assert bus.calibration['shoulder_pan'].homing_offset==103
    assert not motor.connected


@pytest.mark.parametrize('opened,expected',[(0,4000),(50,2500),(100,1000)])
def test_leader_and_dataset_domains_are_explicit(opened,expected):
    cfg,fk,_,mapping,_=context()
    action={f'{n}.pos':float(cfg.start_raw_deg[i]) for i,n in enumerate(ARM)}
    action['gripper.pos']=opened
    q,u=leader_target(action,mapping)
    assert np.allclose(q,cfg.start_urdf_deg) and u==opened
    assert joint_state(q,expected,mapping)[-1]==opened
    assert ee_state(q,expected,mapping,fk)[-1]==pytest.approx(.441305*opened/100)
    assert leader_target(action,mapping,invert=True)[1]==100-opened


@pytest.mark.parametrize('bad',[float('nan'),float('inf')])
def test_nonfinite_actions_rejected(bad):
    cfg,_,_,mapping,_=context()
    action={f'{n}.pos':float(cfg.start_raw_deg[i]) for i,n in enumerate(ARM)}
    action['gripper.pos']=bad
    with pytest.raises(SafetyError):leader_target(action,mapping)


def test_serial_identity_not_tty_number():
    ports=[SimpleNamespace(device='/dev/ttyACM1',serial_number='5ABA005196'),
           SimpleNamespace(device='/dev/ttyACM0',serial_number='5AB0179638')]
    assert resolve_port('5ABA005196',ports=ports)=='/dev/ttyACM1'
    with pytest.raises(SafetyError):resolve_port('5ABA005196','/dev/ttyACM0',ports)
    with pytest.raises(SafetyError):resolve_port('missing',ports=ports)


def session(tmp_path,status='COMPLETE',rgb=False,shape=(4,6,3)):
    root=tmp_path/'session'
    writer=SessionWriter(root,{'fingerprints':{},'identity':{'rotation_convention':'ZYX'}})
    writer.begin('test task',10.)
    for i in range(7):
        row={'monotonic_s':10+i*.05,'rgb_shape':list(shape),
             'observation_ee':[.3,0,.2,0,0,.441305],'action_ee_nominal':[.31,0,.21,0,0,0],
             'action_ee_sent':[.32,0,.22,0,0,.1],
             'observation_joint':[1,2,3,4,5,100],'action_joint_nominal':[2,3,4,5,6,0],
             'action_joint_sent':[3,4,5,6,7,10]}
        writer.append(row,np.full(shape,i,dtype=np.uint8) if rgb else None)
    writer.end(status);writer.close()
    return root


def test_episode_files_and_image_indexes_remain_aligned(tmp_path):
    root=session(tmp_path,rgb=True)
    meta=json.loads((root/'episode_000000/episode.json').read_text())
    rows=[json.loads(l) for l in (root/'episode_000000/samples.jsonl').read_text().splitlines()]
    assert meta['status']=='COMPLETE' and meta['sample_count']==len(rows)==7
    assert all((root/'episode_000000'/r['rgb']).is_file() for r in rows)
    assert [r['frame_index'] for r in rows]==list(range(7))
    with pytest.raises(FileExistsError):SessionWriter(root,{})


class FakeDataset:
    @classmethod
    def create(cls,**kwargs):
        cls.kwargs=kwargs;cls.frames=[];cls.episodes=0;cls.finished=False
        kwargs['root'].mkdir(parents=True)
        return cls()
    def add_frame(self,frame):type(self).frames.append(frame)
    def save_episode(self):type(self).episodes+=1
    def finalize(self):type(self).finished=True


@pytest.mark.parametrize('space',['ee','joint'])
@pytest.mark.parametrize('rgb',[False,True])
def test_exporter_uses_nominal_targets_and_real_timing(tmp_path,space,rgb):
    root=session(tmp_path,rgb=rgb)
    result=exporter.export(root,tmp_path/'dataset','local/test',space=space,dataset_class=FakeDataset)
    assert result['episode_count']==1 and result['sample_count']==4
    assert FakeDataset.finished and FakeDataset.episodes==1
    assert FakeDataset.kwargs['fps']==10
    key='action_ee_nominal' if space=='ee' else 'action_joint_nominal'
    original=json.loads((root/'episode_000000/samples.jsonl').read_text().splitlines()[0])
    assert np.allclose(FakeDataset.frames[0]['action'],original[key])
    assert ('observation.images.camera0' in FakeDataset.frames[0])==rgb


@pytest.mark.parametrize('status',['INTERRUPTED','DISCARDED'])
def test_unfinished_or_discarded_not_exported(tmp_path,status):
    root=session(tmp_path,status=status)
    with pytest.raises(SafetyError,match='No COMPLETE'):
        exporter.export(root,tmp_path/'dataset','local/test',dataset_class=FakeDataset)
    assert not (tmp_path/'dataset').exists()


def test_real_time_gaps_not_hidden_by_claimed_30fps():
    grid,indices=exporter.resample_indices([10.,10.18,10.29],10)
    assert np.allclose(grid,[10.,10.1,10.2]) and indices.tolist()==[0,0,1]
    with pytest.raises(SafetyError,match='gap'):exporter.resample_indices([10.,11.],10)


@pytest.mark.parametrize('rgb',[False,True])
def test_real_pinned_lerobot_writes_local_dataset_without_hub(tmp_path,monkeypatch,rgb):
    monkeypatch.setenv('HF_HUB_OFFLINE','1');monkeypatch.setenv('HF_DATASETS_OFFLINE','1')
    root=session(tmp_path,rgb=rgb)
    result=exporter.export(root,tmp_path/'real_dataset','local/offline_test',use_videos=False)
    assert result['sample_count']==4 and result['hub_upload_performed'] is False
    info=json.loads((tmp_path/'real_dataset/meta/info.json').read_text())
    assert info['total_frames']==4 and info['total_episodes']==1
    assert list((tmp_path/'real_dataset/data').rglob('*.parquet'))


def test_default_rgb_export_encodes_actual_mp4_without_hub(tmp_path,monkeypatch):
    monkeypatch.setenv('HF_HUB_OFFLINE','1');monkeypatch.setenv('HF_DATASETS_OFFLINE','1')
    root=session(tmp_path,rgb=True,shape=(128,128,3))
    result=exporter.export(root,tmp_path/'video_dataset','local/offline_video')
    assert result['sample_count']==4
    assert list((tmp_path/'video_dataset/videos').rglob('*.mp4'))


def test_default_command_is_offline_and_live_authority_is_explicit():
    assert collect.parse_args([]).mode=='validate'
    from capture.live import execute
    with pytest.raises(SafetyError,match='requires'):execute(collect.parse_args(['record']))


def test_off_is_attempted_even_if_watchdog_shutdown_fails():
    from capture.live import release
    calls=[]
    class Bus:
        def disable_torque(self,*a,**kw):calls.append('OFF')
        def sync_read(self,*a,**kw):return dict.fromkeys((*ARM,'gripper'),0)
    class Grip:
        armed=False
        def close_watchdog(self):raise RuntimeError('join failure')
    motor=SimpleNamespace(connected=True,bus=Bus(),disconnect=lambda:calls.append('disconnect'))
    result=release(motor,Grip())
    assert calls==['OFF','disconnect'] and result['errors']


def test_uncertain_off_never_restores_gripper_speed():
    from capture.live import release
    class Bus:
        def disable_torque(self,*a,**kw):raise RuntimeError('no ACK')
        def sync_read(self,*a,**kw):return dict.fromkeys((*ARM,'gripper'),1)
    class Grip:
        armed=True
        def close_watchdog(self):pass
        def disarm(self):pytest.fail('Must not restore speed when OFF is unverified')
    motor=SimpleNamespace(connected=True,bus=Bus(),disconnect=lambda:None)
    assert not release(motor,Grip())['off_verified']
