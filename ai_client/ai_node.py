#!/usr/bin/env python
"""AI 노드 (로봇 쪽): 제어 계층 스냅샷 + 카메라 -> 정책 서버 원격 추론 -> ActionChunk 송신.

    [로봇 PC (Jetson Thor)]                                                  [GPU PC]
    run/run_robot.py (제어 계층 + HAL) --ipc:///tmp/pac_snapshot--> ai_node --tcp REQ/REP--> policy_server.py
                                      <--ipc:///tmp/pac_action----          (pac2026-server)

둘 다 ZeroMQ PUB/SUB + CONFLATE("최신 것 하나만"). action은 AI 쪽이 bind한다.
모델 추론은 서버가 한다 — 이 노드는 torch/lerobot 없이 돈다. seam 특징(observation.environment_state)도
학습 코드와 똑같이 서버가 손목 이미지에서 계산한다(클라이언트에 복사본을 두면 버전이 어긋날 수 있다).

한 번에 추론 하나만 돌린다. 추론이 끝나면 곧바로 다음 스냅샷으로.

카메라
  realsense : 실물 학습 데이터와 똑같이 640x480으로 받아 INTER_AREA로 320x240으로 줄인다. 두 대면 serial로 구분.
  zmq       : 시뮬 HAL(run_robot.py --hal piper-sim)이 렌더해서 흘려주는 카메라 (ipc:///tmp/pac_cam_<이름>)
  blank     : 배관 점검용 회색 화면

좌표 규약 (--state-frame)
  piper_hal_tcp : 제어 계층(HAL)의 펜촉 TCP pose를 모델 학습 규약(Piper SDK 플랜지)으로 바꿔 state로 넣고,
                  모델 청크(플랜지 증분)를 TCP 증분으로 바꿔 보낸다 (frame_adapter.py). Piper 모델이면 이것.
  control       : 제어 pose를 그대로 state로 (제어 pose와 학습 규약이 같은 경우).

실행 예
  # 배관 점검 (서버만 있으면 됨, 로봇·카메라 없이)
  python -m ai_client.ai_node --policy-server tcp://<서버>:5560 --fake-snapshot --dry-run --iterations 30
  # 시뮬 (run_robot.py --hal piper-sim 이 떠 있을 때)
  python -m ai_client.ai_node --policy-server tcp://<서버>:5560 --camera zmq --overview-camera zmq
  # 실물
  python -m ai_client.ai_node --policy-server tcp://<서버>:5560 --camera realsense --wrist-serial 352122271129 \\
      --overview-camera realsense --overview-serial 233622076974

7번째 채널(트리거) -> eef 매핑은 --eef-mode 로 고른다 (기본 off = 펜 토출 안 함).
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_client.chunk_builder import BuildStats, ChunkLimits, EefMode, build_action_chunk  # noqa: E402
from ai_client.protocol import (  # noqa: E402
    AnchorMode,
    CommitTrajectory,
    ControlMode,
    StateSnapshot,
    decode_snapshot,
    encode_chunk,
)
from ai_client.snapshot_adapter import choose_anchor  # noqa: E402

# 모델 규약 (pac2026-server ai_layer/configs/so101_act_bc.py 와 같은 값)
CHUNK_SIZE = 32
DT_AI_SEC = 1.0 / 30.0
IMAGE_KEY = "observation.images.wrist"
OVERVIEW_IMAGE_KEY = "observation.images.overview"
OBS_STATE = "observation.state"
CAMERA_HW = (240, 320)
PROTOCOL_VERSION = 1  # policy_server.py 와 같아야 한다


# ----------------------------------------------------------------------------- 이미지 소스
class ImageSource:
    """get() -> (rgb uint8 (H,W,3), t_capture_ns). 닫을 땐 close()."""

    def get(self) -> tuple[np.ndarray, int]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class BlankImageSource(ImageSource):
    def __init__(self, h: int = CAMERA_HW[0], w: int = CAMERA_HW[1]) -> None:
        self.img = np.full((h, w, 3), 230, dtype=np.uint8)

    def get(self) -> tuple[np.ndarray, int]:
        return self.img.copy(), time.monotonic_ns()


class RealSenseImageSource(ImageSource):
    """Intel RealSense (D405 손목 / D435i 고정) 컬러 프레임.

    실물 학습 데이터(piper_profile.json)와 똑같이 640x480으로 받아 cv2.INTER_AREA로 320x240으로 줄인다 —
    320x240 스트림을 직접 요청하면 센서 모드/화각이 달라질 수 있다. 카메라가 두 대면 serial로 구분.
    t_capture_ns: RealSense 타임스탬프는 자체 시계라서 도착 시각(monotonic)을 쓴다.
    """

    def __init__(self, serial: str | None = None, native_w: int = 640, native_h: int = 480, fps: int = 30) -> None:
        import cv2
        import pyrealsense2 as rs

        self.cv2 = cv2
        self.pipe = rs.pipeline()
        cfg = rs.config()
        if serial:
            cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, native_w, native_h, rs.format.rgb8, fps)
        self.pipe.start(cfg)

    def get(self) -> tuple[np.ndarray, int]:
        frames = self.pipe.wait_for_frames()
        t = time.monotonic_ns()
        color = np.asanyarray(frames.get_color_frame().get_data())
        if color.shape[:2] != CAMERA_HW:
            color = self.cv2.resize(color, CAMERA_HW[::-1], interpolation=self.cv2.INTER_AREA)
        return np.ascontiguousarray(color), t

    def close(self) -> None:
        self.pipe.stop()


class OpenCVImageSource(ImageSource):
    """일반 USB 카메라 (V4L2 index). 320x240 RGB로 맞춘다."""

    def __init__(self, index: int) -> None:
        import cv2

        self.cv2 = cv2
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"카메라 index {index}를 열 수 없다")

    def get(self) -> tuple[np.ndarray, int]:
        ok, bgr = self.cap.read()
        t = time.monotonic_ns()
        if not ok:
            raise RuntimeError("카메라 프레임 읽기 실패")
        bgr = self.cv2.resize(bgr, CAMERA_HW[::-1], interpolation=self.cv2.INTER_AREA)
        return self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB), t

    def close(self) -> None:
        self.cap.release()


class ZmqImageSource(ImageSource):
    """시뮬 HAL(sim/piper_sim_hal.py)이 흘려주는 카메라 — [header JSON {t_ns,h,w}, raw RGB]. 최신 프레임만 보관."""

    def __init__(self, endpoint: str, timeout_s: float = 5.0) -> None:
        import zmq

        self._sock = zmq.Context.instance().socket(zmq.SUB)
        self._sock.setsockopt(zmq.SUBSCRIBE, b"")
        self._sock.setsockopt(zmq.RCVTIMEO, 100)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.setsockopt(zmq.RCVHWM, 2)
        self._sock.connect(endpoint)
        self.endpoint, self.timeout_s = endpoint, timeout_s
        self._latest: tuple[np.ndarray, int] | None = None
        self._lock = threading.Lock()
        self._run = threading.Event()
        self._run.set()
        self._th = threading.Thread(target=self._loop, daemon=True, name=f"cam-rx {endpoint}")
        self._th.start()

    def _loop(self) -> None:
        import zmq

        while self._run.is_set():
            try:
                head, raw = self._sock.recv_multipart()
            except zmq.Again:
                continue
            except zmq.ZMQError:
                break
            h = json.loads(head)
            img = np.frombuffer(raw, dtype=np.uint8).reshape(h["h"], h["w"], 3)
            with self._lock:
                self._latest = (img, int(h["t_ns"]))

    def get(self) -> tuple[np.ndarray, int]:
        t_end = time.monotonic() + self.timeout_s
        while time.monotonic() < t_end:
            with self._lock:
                if self._latest is not None:
                    return self._latest
            time.sleep(0.01)
        raise RuntimeError(f"카메라 스트림 {self.endpoint} 에서 {self.timeout_s}s 동안 프레임 없음")

    def close(self) -> None:
        self._run.clear()
        self._th.join(timeout=1.0)
        self._sock.close(0)


# ----------------------------------------------------------------------------- 스냅샷 소스
class SnapshotSource:
    def latest(self) -> StateSnapshot | None:
        raise NotImplementedError

    def close(self) -> None:
        pass


class FakeSnapshotSource(SnapshotSource):
    """제어 계층 없이 배관 점검용. 측정 pose 고정(펜촉 TCP, 그리기 자세), commit은 비움(OBS_POSE로 강등)."""

    def __init__(self, pose7=(0.30, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)) -> None:
        self._id = 0
        self.pose7 = np.asarray(pose7, dtype=float)

    def latest(self) -> StateSnapshot:
        self._id += 1
        return StateSnapshot(
            snap_id=self._id, t_meas_ns=time.monotonic_ns(), measured=self.pose7.copy(),
            commit=CommitTrajectory(), mode=ControlMode.TRACKING,
        )


class ZmqSnapshotSource(SnapshotSource):
    def __init__(self, endpoint: str) -> None:
        import zmq

        self._sock = zmq.Context.instance().socket(zmq.SUB)
        self._sock.setsockopt(zmq.CONFLATE, 1)
        self._sock.setsockopt(zmq.SUBSCRIBE, b"")
        self._sock.setsockopt(zmq.RCVTIMEO, 100)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.connect(endpoint)
        self._latest: StateSnapshot | None = None
        self._lock = threading.Lock()
        self._run = threading.Event()
        self._run.set()
        self._th = threading.Thread(target=self._loop, daemon=True, name="snapshot-rx")
        self._th.start()

    def _loop(self) -> None:
        import zmq

        while self._run.is_set():
            try:
                payload = self._sock.recv()
            except zmq.Again:
                continue
            except zmq.ZMQError:
                break
            try:
                snap = decode_snapshot(payload)
            except ValueError:
                continue
            with self._lock:
                self._latest = snap

    def latest(self) -> StateSnapshot | None:
        with self._lock:
            return self._latest

    def close(self) -> None:
        self._run.clear()
        self._th.join(timeout=1.0)
        self._sock.close(0)


# ----------------------------------------------------------------------------- 청크 송신
class ChunkSink:
    def send(self, payload: bytes) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass


class DryRunSink(ChunkSink):
    def __init__(self) -> None:
        self.sent: list[bytes] = []

    def send(self, payload: bytes) -> None:
        self.sent.append(payload)


class ZmqChunkSink(ChunkSink):
    def __init__(self, endpoint: str, bind: bool = True) -> None:
        import zmq

        self._sock = zmq.Context.instance().socket(zmq.PUB)
        self._sock.setsockopt(zmq.CONFLATE, 1)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.bind(endpoint) if bind else self._sock.connect(endpoint)
        time.sleep(0.2)  # PUB slow-joiner

    def send(self, payload: bytes) -> None:
        self._sock.send(payload, copy=False)

    def close(self) -> None:
        self._sock.close(0)


# ----------------------------------------------------------------------------- 정책
class ChunkPredictor:
    def predict(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        """obs(uint8 이미지 (H,W,3) + state(9,)) -> (T, 7)"""
        raise NotImplementedError


class ZeroPredictor(ChunkPredictor):
    """서버 없이 배관 점검: 제자리 청크 (증분 0, 트리거 0)."""

    def predict(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.zeros((CHUNK_SIZE, 7), dtype=np.float32)


class RemotePredictor(ChunkPredictor):
    """pac2026-server policy_server.py 에 추론을 맡긴다 (ZeroMQ REQ/REP).

    응답이 timeout 안에 안 오면 소켓을 새로 만들고(REQ는 응답 하나를 잃으면 영영 막힌다) 예외를 올려 이번
    스텝을 건너뛴다 — 제어 계층은 새 청크가 없으면 기존 청크/안전 대기로 처리한다.
    이미지는 압축 없이 보낸다(학습 데이터와 화질을 똑같이 맞추기 위함, 320x240 두 장 ≈ 460KB).
    """

    def __init__(self, endpoint: str, timeout_ms: int = 1000) -> None:
        import zmq

        self.zmq = zmq
        self.endpoint, self.timeout_ms = endpoint, timeout_ms
        self.ctx = zmq.Context.instance()
        self.req_id = 0
        self.last_server_ms = float("nan")
        self._connect()

    def _connect(self) -> None:
        self.sock = self.ctx.socket(self.zmq.REQ)
        self.sock.setsockopt(self.zmq.LINGER, 0)
        self.sock.connect(self.endpoint)

    def predict(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        self.req_id += 1
        wrist = np.ascontiguousarray(obs[IMAGE_KEY], dtype=np.uint8)
        frames = [wrist.tobytes()]
        has_ov = OVERVIEW_IMAGE_KEY in obs
        if has_ov:
            frames.append(np.ascontiguousarray(obs[OVERVIEW_IMAGE_KEY], dtype=np.uint8).tobytes())
        header = {
            "v": PROTOCOL_VERSION, "req_id": self.req_id, "h": wrist.shape[0], "w": wrist.shape[1],
            "state": np.asarray(obs[OBS_STATE], dtype=float).tolist(),
            "env_state": None,  # 서버가 손목 이미지에서 학습 코드와 똑같이 계산한다
            "overview": has_ov,
        }
        self.sock.send_multipart([json.dumps(header).encode(), *frames])
        if not self.sock.poll(self.timeout_ms):
            self.sock.close(0)
            self._connect()
            raise TimeoutError(f"policy server {self.endpoint} 응답 없음 ({self.timeout_ms} ms)")
        reply_frames = self.sock.recv_multipart()
        reply = json.loads(reply_frames[0])
        if reply.get("error"):
            raise RuntimeError(f"policy server: {reply['error']}")
        if reply.get("req_id") != self.req_id:
            raise RuntimeError(f"policy server req_id {reply.get('req_id')} != {self.req_id}")
        self.last_server_ms = float(reply.get("infer_ms", float("nan")))
        return np.frombuffer(reply_frames[1], dtype=np.float32).reshape(reply["shape"]).copy()


# ----------------------------------------------------------------------------- 노드
class AiNode:
    def __init__(
        self,
        predictor: ChunkPredictor,
        snapshots: SnapshotSource,
        images: ImageSource,
        sink: ChunkSink,
        *,
        anchor_prefer: AnchorMode = AnchorMode.COMMIT_END,
        policy_id: int = 1,
        dt_ns: int = int(round(DT_AI_SEC * 1e9)),
        eef_mode: EefMode = EefMode.OFF,
        eef_threshold: float = 0.5,
        n_steps: int | None = None,
        limits: ChunkLimits | None = None,
        verbose: bool = True,
        overview_images: ImageSource | None = None,
        frame=None,
    ) -> None:
        self.predictor = predictor
        self.snapshots = snapshots
        self.images = images
        self.overview_images = overview_images  # 없으면 서버가 검은 화면으로 채운다 (학습 때 드롭아웃으로 배움)
        self.frame = frame  # frame_adapter.PiperTcpToFlange 등 — None이면 제어 pose를 그대로 모델 state로
        self.sink = sink
        self.anchor_prefer = anchor_prefer
        self.policy_id = policy_id
        self.dt_ns = dt_ns
        self.eef_mode = eef_mode
        self.eef_threshold = eef_threshold
        self.n_steps = n_steps
        self.limits = limits or ChunkLimits()
        self.verbose = verbose
        self.seq_id = 0
        self.stats = BuildStats()
        self.infer_ms_hist: list[float] = []

    def step(self) -> bytes | None:
        """스냅샷 하나 -> 청크 하나. 스냅샷이 없거나 추론이 실패하면 None."""
        snap = self.snapshots.latest()
        if snap is None:
            return None
        rgb, t_obs_ns = self.images.get()
        choice = choose_anchor(snap, self.anchor_prefer)

        t0 = time.monotonic()
        obs = {
            IMAGE_KEY: rgb,
            OBS_STATE: self.frame.state9(choice.anchor_pose7) if self.frame is not None else choice.state9,
        }
        if self.overview_images is not None:
            obs[OVERVIEW_IMAGE_KEY], _ = self.overview_images.get()
        try:
            model_chunk = self.predictor.predict(obs)
        except (TimeoutError, RuntimeError) as e:
            print(f"[ai-node] 추론 실패: {e}", flush=True)
            return None
        if self.frame is not None:
            model_chunk = self.frame.chunk_to_tcp(model_chunk, choice.anchor_pose7)
        infer_ms = (time.monotonic() - t0) * 1e3
        self.infer_ms_hist.append(infer_ms)

        self.seq_id += 1
        chunk = build_action_chunk(
            model_chunk, seq_id=self.seq_id, snap_id=choice.snap_id, t_obs_ns=t_obs_ns,
            anchor_mode=choice.anchor_mode, policy_id=self.policy_id, dt_ns=self.dt_ns,
            eef_mode=self.eef_mode, eef_threshold=self.eef_threshold, limits=self.limits,
            n_steps=self.n_steps, stats=self.stats,
        )
        payload = encode_chunk(chunk)
        self.sink.send(payload)
        if self.verbose:
            server_ms = getattr(self.predictor, "last_server_ms", float("nan"))
            print(
                f"[ai-node] seq={chunk.seq_id} snap={chunk.snap_id} anchor={chunk.anchor_mode.name} n={chunk.n_steps} "
                f"왕복={infer_ms:.1f}ms(서버 {server_ms:.1f}) "
                f"Σdp[mm]={np.round(chunk.steps[:, :3].sum(axis=0) * 1000, 1).tolist()} "
                f"eef={int(chunk.eef.sum())}/{chunk.n_steps} clipped(pos/rot)={self.stats.pos_clipped_steps}/{self.stats.rot_clipped_steps}",
                flush=True,
            )
        return payload

    def run(self, iterations: int = 0, min_period_s: float = 0.0) -> None:
        i = 0
        try:
            while iterations <= 0 or i < iterations:
                t0 = time.monotonic()
                out = self.step()
                if out is None:
                    time.sleep(0.01)
                    continue
                i += 1
                rest = min_period_s - (time.monotonic() - t0)
                if rest > 0:
                    time.sleep(rest)
        except KeyboardInterrupt:
            pass
        finally:
            self.close()

    def close(self) -> None:
        self.snapshots.close()
        self.images.close()
        if self.overview_images is not None:
            self.overview_images.close()
        self.sink.close()
        if self.infer_ms_hist:
            a = np.array(self.infer_ms_hist)
            print(f"[ai-node] done. chunks={self.stats.chunks} 왕복 p50={np.median(a):.1f}ms p95={np.percentile(a, 95):.1f}ms "
                  f"max_step_seen pos={self.stats.max_pos_step_seen:.4f}m rot={self.stats.max_rot_step_seen:.4f}rad")


# ----------------------------------------------------------------------------- CLI
def _image_source(kind: str, *, serial: str | None, index: int | None, zmq_endpoint: str) -> ImageSource | None:
    if kind == "none":
        return None
    if kind == "blank":
        return BlankImageSource()
    if kind == "realsense":
        return RealSenseImageSource(serial=serial)
    if kind == "opencv":
        if index is None:
            raise SystemExit("opencv 카메라는 index가 필요하다")
        return OpenCVImageSource(index)
    if kind == "zmq":
        return ZmqImageSource(zmq_endpoint)
    raise SystemExit(f"알 수 없는 카메라 종류 {kind}")


def main() -> None:
    ap = argparse.ArgumentParser(description="로봇 쪽 AI 노드 (원격 추론)")
    ap.add_argument("--policy-server", default=None, help="정책 서버 예: tcp://100.x.y.z:5560 (없으면 0 청크 = 배관 점검)")
    ap.add_argument("--policy-timeout-ms", type=int, default=1000)
    ap.add_argument("--state-frame", choices=["control", "piper_hal_tcp"], default="piper_hal_tcp",
                    help="piper_hal_tcp: HAL 펜촉 TCP <-> 모델 플랜지 변환 (Piper 모델) / control: 변환 없음")
    ap.add_argument("--action-endpoint", default="ipc:///tmp/pac_action")
    ap.add_argument("--snapshot-endpoint", default="ipc:///tmp/pac_snapshot")
    ap.add_argument("--dry-run", action="store_true", help="청크를 제어 계층으로 보내지 않고 인코딩까지만")
    ap.add_argument("--fake-snapshot", action="store_true", help="제어 계층 없이 가짜 스냅샷 사용")
    ap.add_argument("--camera", choices=["blank", "realsense", "opencv", "zmq"], default="blank", help="손목 카메라")
    ap.add_argument("--wrist-serial", default=None)
    ap.add_argument("--wrist-index", type=int, default=None)
    ap.add_argument("--wrist-endpoint", default="ipc:///tmp/pac_cam_wrist")
    ap.add_argument("--overview-camera", choices=["none", "blank", "realsense", "opencv", "zmq"], default="none",
                    help="고정 카메라 (none이면 서버가 검은 화면으로 채운다)")
    ap.add_argument("--overview-serial", default=None)
    ap.add_argument("--overview-index", type=int, default=None)
    ap.add_argument("--overview-endpoint", default="ipc:///tmp/pac_cam_overview")
    ap.add_argument("--anchor", choices=["obs", "commit"], default="commit")
    ap.add_argument("--policy-id", type=int, default=1, help="control/config/chunk_policy.json 의 policy_id (1 = seam-welding)")
    ap.add_argument("--eef-mode", choices=[m.value for m in EefMode], default=EefMode.OFF.value,
                    help="트리거 -> 펜 토출. 기본 off(토출 안 함). 모델 트리거를 쓰려면 gripper_threshold")
    ap.add_argument("--eef-threshold", type=float, default=0.5, help="gripper_threshold 모드의 기준값 (모델 트리거는 0~1)")
    ap.add_argument("--robot-config", default=str(Path(__file__).resolve().parents[1] / "hal" / "config" / "piper.json"),
                    help="로봇 사양 json — v_max/w_max로 청크를 미리 자른다(제어 계층 validator는 한 스텝이라도 넘으면 청크 전체를 거부)")
    ap.add_argument("--n-steps", type=int, default=None, help="청크 앞 n 스텝만 송신 (기본 전체 32)")
    ap.add_argument("--iterations", type=int, default=0, help="0 이면 Ctrl-C 까지")
    ap.add_argument("--min-period", type=float, default=0.0, help="청크 사이 최소 간격 [s]")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    predictor = RemotePredictor(args.policy_server, args.policy_timeout_ms) if args.policy_server else ZeroPredictor()
    snapshots = FakeSnapshotSource() if args.fake_snapshot else ZmqSnapshotSource(args.snapshot_endpoint)
    images = _image_source(args.camera, serial=args.wrist_serial, index=args.wrist_index, zmq_endpoint=args.wrist_endpoint)
    overview = _image_source(args.overview_camera, serial=args.overview_serial, index=args.overview_index,
                             zmq_endpoint=args.overview_endpoint)
    sink = DryRunSink() if args.dry_run else ZmqChunkSink(args.action_endpoint, bind=True)
    frame = None
    if args.state_frame == "piper_hal_tcp":
        from ai_client.frame_adapter import PiperTcpToFlange

        frame = PiperTcpToFlange()

    caps = json.loads(Path(args.robot_config).read_text(encoding="utf-8"))
    # 2% 여유: 제어 계층 validator 와 같은 값으로 자르면 부동소수 반올림으로 경계에서 가끔 거부된다
    limits = ChunkLimits(v_max=0.98 * float(caps.get("v_max", ChunkLimits.v_max)),
                         w_max=0.98 * float(caps.get("w_max", ChunkLimits.w_max)))
    node = AiNode(
        predictor, snapshots, images, sink, limits=limits,
        anchor_prefer=AnchorMode.COMMIT_END if args.anchor == "commit" else AnchorMode.OBS_POSE,
        policy_id=args.policy_id, eef_mode=EefMode(args.eef_mode), eef_threshold=args.eef_threshold,
        n_steps=args.n_steps, verbose=not args.quiet, overview_images=overview, frame=frame,
    )
    print(f"[ai-node] predictor={'remote:' + args.policy_server if args.policy_server else 'zero'} "
          f"state_frame={args.state_frame} camera={args.camera} overview={args.overview_camera} "
          f"snapshots={'fake' if args.fake_snapshot else args.snapshot_endpoint} "
          f"sink={'dry-run' if args.dry_run else args.action_endpoint} eef_mode={args.eef_mode} "
          f"v_max={limits.v_max} w_max={limits.w_max} ({Path(args.robot_config).name})", flush=True)
    node.run(iterations=args.iterations, min_period_s=args.min_period)


if __name__ == "__main__":
    main()
