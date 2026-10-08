#!/usr/bin/env python3
"""Validate/teleoperate/record the same calibrated robot; no auto calibration."""
import argparse
import json

from capture.common import context,fingerprints
from control.safety import SafetyError


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['validate','ports','teleop','record'],nargs='?',default='validate')
    p.add_argument('--port');p.add_argument('--leader-port')
    p.add_argument('--confirm-live-io',action='store_true');p.add_argument('--environment-cleared',action='store_true')
    p.add_argument('--yes',action='store_true',help='Skip first Enter only; fresh leader alignment still requires Enter')
    p.add_argument('--invert-leader-gripper',action='store_true')
    p.add_argument('--out',type=__import__('pathlib').Path)
    p.add_argument('--task',default='pick and place the target object')
    p.add_argument('--camera',choices=['none','opencv','realsense'],default='none')
    p.add_argument('--camera-device');p.add_argument('--camera-serial')
    p.add_argument('--width',type=int,default=640);p.add_argument('--height',type=int,default=480)
    p.add_argument('--episode-seconds',type=float,default=0,help='0: stop each episode manually with s')
    p.add_argument('--episodes',type=int,default=0,help='0: continue until q; positive: stop after this many saved episodes')
    a=p.parse_args(argv)
    if not 0<=a.episode_seconds<=3600 or not 0<=a.episodes<=10000:p.error('Invalid bounded episode duration/count')
    if not 1<=a.width<=4096 or not 1<=a.height<=4096:p.error('Invalid image dimensions')
    return a


def main(argv=None):
    a=parse_args(argv)
    if a.mode=='validate':
        cfg,_,gravity,_,identity=context()
        print(json.dumps({'status':'PASS','identity':identity,'fingerprints':fingerprints(),
                          'hardware_access':0,'network_access':0},indent=2));return 0
    if a.mode=='ports':
        from serial.tools import list_ports
        for p in list_ports.comports():
            if p.serial_number:print(f'{p.device}\t{p.description}\tserial={p.serial_number}')
        return 0
    from capture.live import execute
    print('결과:',execute(a));return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except (SafetyError,KeyboardInterrupt,RuntimeError,ConnectionError) as exc:
        raise SystemExit(f'STOP: {exc}')
