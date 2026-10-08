"""Preserved deploy arm control + calibrated leader + PAC raw gripper."""
from __future__ import annotations

import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import time

import numpy as np

from .common import ROOT,ARM,context,ee_state,joint_state,leader_target,resolve_port,fingerprints
from .camera import open_camera,latest_rgb
from .storage import SessionWriter
from control.motor_io import MotorIO,ALL_MOTORS
from control.safety import SafetyError


def checked_leader(identity,port):
    from lerobot.teleoperators.so_leader import SO101Leader,SO101LeaderConfig
    leader=SO101Leader(SO101LeaderConfig(port=port,id=identity['leader_id'],
                                       calibration_dir=ROOT/'calibration/leader',use_degrees=True))
    if set(leader.calibration)!=set(ALL_MOTORS):raise SafetyError('Incomplete existing leader calibration')
    grip=leader.calibration['gripper']
    if abs(grip.range_max-grip.range_min)<100:raise SafetyError('Leader gripper calibration range is too small')
    try:
        # Do not invoke connect(calibrate=True)/configure(), which can rewrite
        # mode/calibration. Existing same-robot values are verified, not fixed up.
        leader.bus.connect()
        if not leader.is_calibrated:raise SafetyError('Leader EEPROM/calibration mismatch; no auto-recalibration')
        for n,c in leader.calibration.items():
            for reg,expected in [('Torque_Enable',0),('Operating_Mode',0),('Status',0),('Homing_Offset',c.homing_offset)]:
                if int(leader.bus.read(reg,n,normalize=False))!=expected:
                    raise SafetyError(f'Leader {n} {reg} mismatch; support and inspect, no automatic writes')
        return leader
    except BaseException:
        if leader.bus.is_connected:leader.disconnect()
        raise


def make_row(live,nominal,action,desired_open,grip_raw,grip_goal,mapping,fk,started):
    actual=live.last_actual.copy()
    desired_raw=int(round(4000-30*desired_open))
    raw=live.motor.read_present_positions(normalized=False).positions
    return {'monotonic_s':live.last_tick,'elapsed_s':live.last_tick-started,
            'leader_action':{k:float(v) for k,v in action.items()},
            'raw_position':{n:int(raw[n]) for n in ALL_MOTORS},
            'raw_position_sample_monotonic_s':time.monotonic(),
            'q_actual_urdf_deg':actual.tolist(),'q_nominal_urdf_deg':nominal.tolist(),
            'q_sent_urdf_deg':live.last_command.tolist(),'gripper_desired_raw':desired_raw,
            'gripper_sent_raw':int(grip_goal),'gripper_actual_raw':int(grip_raw),
            'observation_joint':joint_state(actual,grip_raw,mapping),
            'action_joint_nominal':joint_state(nominal,desired_raw,mapping),
            'action_joint_sent':joint_state(live.last_command,grip_goal,mapping),
            'observation_ee':ee_state(actual,grip_raw,mapping,fk),
            'action_ee_nominal':ee_state(nominal,desired_raw,mapping,fk),
            'action_ee_sent':ee_state(live.last_command,grip_goal,mapping,fk),
            'tcp_actual_transform':fk.forward_kinematics(np.deg2rad(actual)).tolist(),
            'gravity_bias_deg':live.controller.last_gravity.gravity_bias_deg.tolist(),
            'feedback_correction_deg':live.controller.last_correction_deg.tolist()}


def release(motor,gripper):
    """OFF first; no profile restore while OFF readback is uncertain."""
    errors=[]
    if gripper is not None:
        try:gripper.close_watchdog()
        except Exception as exc:errors.append(f'Watchdog stop: {exc}')
    if motor is not None and motor.connected:
        try:
            motor.bus.disable_torque(list(ALL_MOTORS),num_retry=2)
        except Exception as exc:errors.append(f'OFF acknowledgement: {exc}')
        try:
            readback=motor.bus.sync_read('Torque_Enable',list(ALL_MOTORS),normalize=False)
            off=set(readback)==set(ALL_MOTORS) and all(int(v)==0 for v in readback.values())
        except Exception as exc:
            errors.append(f'OFF readback: {exc}');off=False
        if off and gripper is not None and gripper.armed:
            try:gripper.disarm()
            except Exception as exc:errors.append(f'Gripper restore: {exc}')
        if not off:
            errors.append('TORQUE OFF UNCONFIRMED: CUT MOTOR POWER NOW; no gripper profile restore')
        try:motor.disconnect()
        except Exception as exc:errors.append(f'Disconnect: {exc}')
    if errors:
        print('\n'.join(errors),flush=True)
    return {'off_verified':not errors,'errors':errors}


def execute(args):
    if not args.confirm_live_io or not args.environment_cleared:
        raise SafetyError('Live collection requires --confirm-live-io --environment-cleared')
    import check_ee_tracking as bench
    from pac_so101.safety import Gripper,Profile,port_identity
    from pac_so101.alignment import render,aligned

    cfg,fk,gravity,mapping,identity=context()
    follower_port=resolve_port(identity['follower_serial'],args.port)
    leader_port=resolve_port(identity['leader_serial'],args.leader_port)
    if Path(follower_port).resolve()==Path(leader_port).resolve():raise SafetyError('Leader and follower ports must differ')
    record={'targets':[],'start_alignment':True}
    _,_,limits=bench.read_only_preflight(cfg,mapping,fk,record,follower_port,False)
    leader=motor=gripper=camera=writer=None
    armed=False;status='INTERRUPTED';error=None;cleanup={}
    out=args.out or ROOT/'data'/datetime.now(timezone.utc).strftime('capture_%Y%m%d_%H%M%S_%f')
    try:
        leader=checked_leader(identity,leader_port)
        camera=open_camera(args)  # Camera failure must occur BEFORE any follower torque.
        profile=Profile.load(ROOT/identity['gripper_profile'])
        if (profile.open_raw,profile.closed_raw)!=(1000,4000):raise SafetyError('Gripper endpoint mismatch')
        if not args.yes:
            if input(f'Follower={follower_port}, Leader={leader_port}. Clear full swept volume/support arm. Enter: '):
                raise SafetyError('Cancelled')
        metadata={'schema':1,'task':args.task,'identity':identity,'fingerprints':fingerprints(),
                  'camera':{'type':args.camera,'device':args.camera_device,'serial':args.camera_serial,
                            'requested_width':args.width,'requested_height':args.height},
                  'control_hz_requested':30,'export_default_hz':10,
                  'action_semantics':'nominal leader goals; sent corrected goals retained separately',
                  'pose_source':'Encoder FK, not externally measured physical TCP',
                  'rgb_timestamp_clock':'perf_counter (host capture, not hardware exposure time)',
                  'started_utc':datetime.now(timezone.utc).isoformat()}
        writer=SessionWriter(out,metadata)
        motor=MotorIO(follower_port,cfg.motor_calibration,cfg.deployment['motor']['pid'],
                      disable_torque_on_disconnect=True)
        motor.connect(permit_motion=True)
        q,raw,_=bench.sample_actual(motor,mapping,fk,enforce_urdf_limits=False)
        plan=bench.startup_return_plan(raw,limits,mapping)
        gripper=Gripper(motor.bus,torque_limit=500,max_step=200)
        gripper.verify(profile,identity['follower_id'],port_identity(follower_port))
        motor.write_goal_ticks(plan['goals'])
        armed=True  # ACK loss may still enable torque; cleanup must attempt OFF.
        motor.bus.enable_torque(list(ARM),num_retry=2)
        with bench.keyboard_commands() as poll,(Path(out)/'startup.csv').open('x',newline='') as stream:
            columns=['run_id','point_id','elapsed_s','stage','dx_mm','dy_mm','dz_mm','trajectory_error_mm','fixed_target_error_mm']
            columns += [f'{kind}_{n}_deg' for kind in ('actual','nominal') for n in ARM]
            startup_writer=csv.DictWriter(stream,fieldnames=columns);startup_writer.writeheader()
            if plan['affected']:
                q,info=bench.return_inside_boundary(motor,plan,cfg,mapping,fk,limits,poll,startup_writer,stream)
                cleanup['initial_inward_alignment']=info
            live=bench.LiveArmControl(cfg,fk,gravity,mapping,motor,limits,q,int(raw['gripper']),90,
                                      enforce_urdf_limits=False)
            cleanup['start_alignment']=bench.move_to_deploy_start(live,cfg,fk,poll,startup_writer,stream,3.)
            print('리더를 팔로워에 맞춘 뒤 Enter. q: 토크 OFF. 정렬 중 팔 토크는 유지됩니다.')
            next_notice=0.
            while True:
                key=poll()
                if key=='q':status='COMPLETE';return out
                live.tick(cfg.start_urdf_deg)
                action=leader.get_action()
                nominal,opened=leader_target(action,mapping,args.invert_leader_gripper)
                follower=dict(zip([f'{n}.pos' for n in (*ARM,'gripper')],
                                  joint_state(live.last_actual,gripper.position(),mapping)))
                displayed={**action,'gripper.pos':opened}
                if time.monotonic()>=next_notice:
                    print(render(displayed,follower),flush=True);next_notice=time.monotonic()+1
                if key in ('\n','\r') and aligned(displayed,follower):
                    # Fresh positions/action are the samples above, not cached GUI values.
                    break
                time.sleep(cfg.control_period_s)
            with gripper.lock:
                gripper.arm(profile.bounds)
                live.gripper_raw=gripper._last_goal
            gripper.start_watchdog()
            print('텔레옵 시작. r: 새 에피소드 기록 / s: 저장 / d: 폐기 표시(파일 보존) / q: OFF 종료')
            print(f'저장 위치: {out}')
            started=time.monotonic();last_notice=started;completed=0
            while True:
                cycle=time.monotonic();writer.check()
                key=poll()
                if key=='q':
                    writer.end('COMPLETE');status='COMPLETE';break
                if args.mode=='record':
                    if key=='r' and writer.active is None:
                        print(f'에피소드 {writer.begin(args.task,cycle)} 기록 시작')
                    elif key in ('s','d') and writer.active is not None:
                        meta=writer.end('COMPLETE' if key=='s' else 'DISCARDED')
                        if key=='s':completed+=1
                        print(f"에피소드 {meta['id']} {meta['status']} / {meta['sample_count']} 샘플")
                action=leader.get_action()
                nominal,opened=leader_target(action,mapping,args.invert_leader_gripper)
                # One shared lock prevents the raw-gripper watchdog and arm
                # sync writes from racing on the SAME Feetech serial bus.
                with gripper.lock:
                    gripper.command_percent(profile,opened)
                    live.gripper_raw=gripper._last_goal  # Arm writes must NOT overwrite the grip goal.
                    actual,pose=live.tick(nominal)
                    if writer.active is not None:
                        row=make_row(live,nominal,action,opened,gripper.position(),gripper._last_goal,
                                     mapping,fk,started)
                    else:row=None
                if row is not None:
                    rgb,rgb_meta=latest_rgb(camera)
                    row.update(rgb_meta);row['control_cycle_wall_s']=time.monotonic()-cycle
                    writer.append(row,rgb)
                    if args.episode_seconds and cycle-writer.active['started_monotonic_s']>=args.episode_seconds:
                        writer.end('COMPLETE');completed+=1;print('에피소드 시간 도달: 저장. 환경 리셋 후 r로 다음 기록')
                if args.episodes and completed>=args.episodes:
                    status='COMPLETE';break
                if time.monotonic()-last_notice>=2:
                    print(f"텔레옵 {'REC' if writer.active else '대기'} / 저장 {completed} / 현재 샘플 {writer.samples}")
                    last_notice=time.monotonic()
                time.sleep(max(0,cfg.control_period_s-(time.monotonic()-cycle)))
        return out
    except BaseException as exc:
        error=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        # Motor OFF BEFORE waiting for disk/video work. Interrupted episodes
        # are preserved but excluded by the default dataset exporter.
        if motor is not None and (armed or motor.connected):cleanup.update(release(motor,gripper))
        if leader is not None and leader.bus.is_connected:
            try:leader.disconnect()
            except Exception as exc:cleanup['leader_disconnect_error']=str(exc)
        if camera is not None and camera.is_connected:
            try:camera.disconnect()
            except Exception as exc:cleanup['camera_disconnect_error']=str(exc)
        if writer is not None:
            try:
                if writer.active is not None:writer.end('COMPLETE' if status=='COMPLETE' else 'INTERRUPTED')
                writer.close()
            finally:
                (writer.root/'run_status.json').write_text(json.dumps({'status':status,'error':error,**cleanup},indent=2)+'\n')
