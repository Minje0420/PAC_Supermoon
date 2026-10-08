"""Full collect->episode->OFF workflow with fake motors/clock, no live I/O."""
from contextlib import contextmanager
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import collect
from capture import live as capture_live
from capture.common import context,ARM
from control.motor_io import ALL_MOTORS
from control.safety import SafetyError


class Clock:
    now=0.
    def monotonic(self):return self.now
    def sleep(self,dt):self.now+=max(dt,1e-6)


class FakeMotor:
    def __init__(self,cfg,mapping):
        self.mapping=mapping;self.connected=False;self.bus=self
        self.raw={**mapping.arm_degrees_to_raw_ticks(cfg.start_raw_deg),'gripper':2500}
        self.torque=dict.fromkeys(ALL_MOTORS,0);self.registers={};self.goals=[]
        self.writes=[];self.pid=cfg.deployment['motor']['pid'];self.disables=[]
    def connect(self,**kwargs):self.connected=True
    def disconnect(self):self.connected=False
    def read_present_positions(self,normalized):
        if normalized:
            positions={n:(self.raw[n]-(self.mapping.calibration[n]['range_min']+
                                      self.mapping.calibration[n]['range_max'])/2)*360/4095 for n in ARM}
            positions['gripper']=50.
        else:positions=dict(self.raw)
        return SimpleNamespace(positions=positions)
    def write_goal_ticks(self,goals):
        self.goals.append(dict(goals))
        for n,value in goals.items():
            self.registers['Goal_Position',n]=value
            if self.torque[n]:self.raw[n]=value
    def enable_torque(self,names,num_retry):
        if isinstance(names,str):names=[names]
        for n in names:
            self.torque[n]=1
            if ('Goal_Position',n) in self.registers:self.raw[n]=self.registers['Goal_Position',n]
    def disable_torque(self,names,num_retry):
        self.disables.append(list(names))
        for n in names:self.torque[n]=0
    def sync_read(self,reg,names=None,normalize=False):
        return {n:self.read(reg,n,normalize) for n in (names or ALL_MOTORS)}
    def read(self,reg,n,normalize=False,num_retry=0):
        if reg=='Torque_Enable':return self.torque[n]
        if reg=='Present_Position':return self.raw[n]
        if (reg,n) in self.registers:return self.registers[reg,n]
        cal=self.mapping.calibration[n]
        return {'ID':cal['id'],'Model_Number':777,'Firmware_Major_Version':3,
                'Firmware_Minor_Version':10,'Operating_Mode':0,'Homing_Offset':cal['homing_offset'],
                'Phase':12,'Angular_Resolution':1,'Min_Position_Limit':0 if n=='gripper' else cal['range_min'],
                'Max_Position_Limit':4095 if n=='gripper' else cal['range_max'],
                'Status':0,'Present_Velocity':0,'Torque_Limit':500,'Max_Torque_Limit':500,
                'Goal_Velocity':0,'Goal_Time':0,'Acceleration':0,'Lock':1}.get(reg,0)
    def write(self,reg,n,value,normalize=False,num_retry=0):
        self.writes.append((reg,n,value,dict(self.torque)))
        self.registers[reg,n]=value
        if reg=='Torque_Enable':self.torque[n]=value
        if reg=='Goal_Position' and self.torque[n]:self.raw[n]=value


@pytest.mark.parametrize('initial_elbow',[None,4000])
@pytest.mark.parametrize('opened',[0.,50.,100.])
def test_recording_starts_after_alignment_no_arm_speed_writes_and_off_before_flush(monkeypatch,tmp_path,initial_elbow,opened):
    import check_ee_tracking as bench
    cfg,fk,gravity,mapping,identity=context()
    clock=Clock();motor=FakeMotor(cfg,mapping)
    if initial_elbow is not None:motor.raw['elbow_flex']=initial_elbow
    monkeypatch.setattr(bench.time,'monotonic',clock.monotonic)
    monkeypatch.setattr(bench.time,'sleep',clock.sleep)
    monkeypatch.setattr(capture_live,'resolve_port',lambda serial,explicit:serial)
    monkeypatch.setattr(capture_live,'MotorIO',lambda *a,**kw:motor)
    limits={n:(c['range_min'],c['range_max']) for n,c in mapping.calibration.items()}
    limits['gripper']=(0,4095)
    monkeypatch.setattr(bench,'read_only_preflight',lambda *a:(cfg.start_urdf_deg,motor.raw.copy(),limits))
    action={f'{n}.pos':float(cfg.start_raw_deg[i]) for i,n in enumerate(ARM)}
    action['gripper.pos']=opened
    leader=SimpleNamespace(get_action=lambda:dict(action),bus=SimpleNamespace(is_connected=True),
                           disconnect=lambda:None)
    monkeypatch.setattr(capture_live,'checked_leader',lambda *a:leader)
    monkeypatch.setattr(capture_live,'open_camera',lambda a:None)
    monkeypatch.setattr('pac_so101.safety.port_identity',lambda p:'usb:6790:21971:5ABA005196')
    commands=iter(['\n','r',None,None,None,None,None,'s','q'])
    def poll():
        return next(commands,None) if clock.now>3.7 else None
    @contextmanager
    def keys():yield poll
    monkeypatch.setattr(bench,'keyboard_commands',keys)
    original_close=capture_live.SessionWriter.close
    def off_before_close(writer):
        assert all(v==0 for v in motor.torque.values())
        return original_close(writer)
    monkeypatch.setattr(capture_live.SessionWriter,'close',off_before_close)
    args=collect.parse_args(['record','--out',str(tmp_path/'capture'),
                             '--confirm-live-io','--environment-cleared','--yes'])
    capture_live.execute(args)
    root=tmp_path/'capture'
    status=json.loads((root/'run_status.json').read_text())
    assert status['status']=='COMPLETE' and status['off_verified']
    assert all(v==0 for v in motor.torque.values()) and not motor.connected
    assert motor.disables[-1]==list(ALL_MOTORS)
    episode=json.loads((root/'episode_000000/episode.json').read_text())
    assert episode['status']=='COMPLETE' and episode['sample_count']>=5
    rows=[json.loads(l) for l in (root/'episode_000000/samples.jsonl').read_text().splitlines()]
    assert all(len(r['observation_ee'])==len(r['action_ee_nominal'])==6 for r in rows)
    assert all(r['gripper_actual_raw']==r['gripper_sent_raw'] for r in rows)
    assert all(1000<=r['gripper_sent_raw']<=4000 for r in rows)
    if opened==50:assert all(r['gripper_actual_raw']==2500 for r in rows)
    else:
        assert any(r['gripper_actual_raw']!=2500 for r in rows)
        direction=1 if opened==0 else -1
        sequence=[2500]+[r['gripper_actual_raw'] for r in rows]
        assert all(0<=direction*(b-a)<=200 for a,b in zip(sequence,sequence[1:]))
    assert all(np.allclose(r['q_nominal_urdf_deg'],cfg.start_urdf_deg) for r in rows)
    assert not any(reg in ('Goal_Velocity','Goal_Time','Acceleration') and n in ARM for reg,n,_,_ in motor.writes)
    assert all(limits[n][0]<=value<=limits[n][1] for goals in motor.goals for n,value in goals.items())
    assert status['start_alignment']['status']=='REACHED'


def test_camera_failure_occurs_before_torque_and_any_motor_writes(monkeypatch,tmp_path):
    import check_ee_tracking as bench
    cfg,_,_,mapping,_=context()
    monkeypatch.setattr(capture_live,'resolve_port',lambda serial,explicit:serial)
    monkeypatch.setattr(bench,'read_only_preflight',lambda *a:(cfg.start_urdf_deg,{},{}))
    leader=SimpleNamespace(bus=SimpleNamespace(is_connected=True),disconnect=lambda:None)
    monkeypatch.setattr(capture_live,'checked_leader',lambda *a:leader)
    monkeypatch.setattr(capture_live,'MotorIO',lambda *a,**kw:pytest.fail('Camera must open before live motor connection'))
    def failed_camera(a):raise SafetyError('No camera')
    monkeypatch.setattr(capture_live,'open_camera',failed_camera)
    args=collect.parse_args(['record','--out',str(tmp_path/'capture'),
                             '--confirm-live-io','--environment-cleared','--yes'])
    with pytest.raises(SafetyError,match='No camera'):capture_live.execute(args)
    assert not (tmp_path/'capture').exists()
