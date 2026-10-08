"""Explicit optional camera selection; no discovery/USB opens on import."""
import time

import numpy as np

from control.safety import SafetyError


def open_camera(args):
    if args.camera=='none':return None
    if args.camera=='opencv':
        if args.camera_device is None:raise SafetyError('--camera opencv requires --camera-device')
        from lerobot.cameras.opencv import OpenCVCamera,OpenCVCameraConfig
        from pathlib import Path
        value=args.camera_device
        value=int(value) if value.isdigit() else Path(value)
        camera=OpenCVCamera(OpenCVCameraConfig(index_or_path=value,fps=30,
                                             width=args.width,height=args.height))
    else:
        if not args.camera_serial:raise SafetyError('--camera realsense requires --camera-serial (no guessed camera identity)')
        from lerobot.cameras.realsense import RealSenseCamera,RealSenseCameraConfig
        camera=RealSenseCamera(RealSenseCameraConfig(serial_number_or_name=args.camera_serial,
                                                   fps=30,width=args.width,height=args.height,use_depth=False))
    try:
        camera.connect()
        latest_rgb(camera)
        return camera
    except BaseException:
        if camera.is_connected:camera.disconnect()
        raise


def latest_rgb(camera):
    if camera is None:return None,{}
    # Freeze pixels and their host-capture timestamp under the upstream lock.
    with camera.frame_lock:
        frame=getattr(camera,'latest_color_frame',None)
        if frame is None:frame=getattr(camera,'latest_frame',None)
        timestamp=camera.latest_timestamp
        if frame is None or timestamp is None:raise SafetyError('No RGB frame available')
        frame=np.array(frame,copy=True)
    age_ms=(time.perf_counter()-timestamp)*1000
    if not 0<=age_ms<=500:raise SafetyError(f'RGB is stale/invalid: {age_ms:.1f}ms')
    if frame.dtype!=np.uint8 or frame.ndim!=3 or frame.shape[2]!=3:
        raise SafetyError('Expected uint8 RGB HxWx3')
    return frame,{'rgb_capture_perf_counter_s':timestamp,'rgb_age_ms':age_ms,
                  'rgb_shape':list(frame.shape)}
