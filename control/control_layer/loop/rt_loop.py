"""제어 계층 1kHz 메인 루프 (모든 블록을 조립하는 곳).

한 틱에서 하는 일 (다이어그램 위에서 아래로)
    1. HAL 상태 읽기 -> pose 이력에 기록
    2. 수신 버퍼 poll -> anchor 결정 -> 절대 궤적 생성 -> 검증 -> 예약(또는 폐기)
    3. 시퀀스 재생 (시간 정렬 + 보간 + 블렌딩 + 재생 배율)
    4. 상태기계 갱신 (TRACKING / DRAINING / HOLDING / FAULT)
    5. 노이즈 필터링
    6. Admittance 보정
    7. 속도/가속도 리미터
    8. HAL 로 목표 EE pose + EEF 신호 송신
    9. 스냅샷 발행 (AI 계층 피드백: 측정 pose + 약속 궤적 + 추정 지연)

RT 안전 규칙
    - 이 루프 안에서 소켓/파일/락 대기를 하지 않는다. 수신은 별도 스레드 + Mailbox.
    - 청크 -> 절대 궤적 변환은 비용이 있지만 청크 도착 시(수십 ms 마다) 한 번뿐이다.
      더 엄격히 가려면 수신 스레드로 옮기면 된다 (ChunkTrack 생성만 옮기면 됨).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from ..compliance.admittance import Admittance, AdmittanceParams
from ..geometry.se3 import Pose, log_so3, pose_minus
from ..hal_client.base import HalClient
from ..ingest.anchor_resolver import AnchorResolver
from ..ingest.receive_buffer import ChunkReceiveBuffer
from ..ingest.validator import ChunkValidator
from ..metrics.collector import MetricsCollector, MetricsConfig
from ..policy import PolicyTable
from ..protocol.messages import ControlMode
from ..protocol.monitor_codec import chunk_frame, encode, pose_to_list, state_frame
from ..protocol.snapshot_codec import encode_snapshot
from ..signal.limits import PoseRateLimiter
from ..signal.one_euro import PoseOneEuro
from ..state.latency_monitor import LatencyMonitor
from ..state.mode import ModeMachine, ModeParams
from ..state.pose_history import PoseHistory
from ..state.snapshot import SnapshotPublisher, SnapshotRegistry
from ..trajectory.blender import OffsetBlender
from ..trajectory.chunk_track import ChunkTrack
from ..trajectory.player import SequencePlayer
from ..trajectory.rate_scaler import RateScaler
from ..transport.base import Publisher
from .telemetry import TelemetryLog, TickLog

NS = 1e-9


@dataclass
class LoopConfig:
    period_ns: int = 1_000_000  # 1 kHz
    snapshot_period_ns: int = 33_333_333  # 30 Hz (카메라 프레임 레이트에 맞춘다)
    commit_dt_ns: int = 10_000_000
    mode: ModeParams = field(default_factory=ModeParams)
    admittance: AdmittanceParams = field(default_factory=AdmittanceParams)
    filter_enabled: bool = True
    limiter: dict = field(default_factory=lambda: dict(v_max=0.30, a_max=3.0, w_max=2.0, alpha_max=20.0))
    default_policy_id: int = 1
    log_enabled: bool = True
    # 모니터 송신 주기 (틱 단위). 0 이면 끔. 1kHz 루프에서 20 = 50 Hz.
    monitor_decim: int = 20
    # --- HAL 이상 판정 ---
    apply_capabilities: bool = True   # 기동 시 hal.capabilities() 를 설정에 반영
    hal_fault_after: int = 3          # ok=False 가 이만큼 연속되면 FAULT
    hal_stale_after_ms: float = 50.0  # 측정 시각이 이 시간 동안 안 바뀌면 FAULT (0 이면 끔)


class ControlLoop:
    def __init__(
        self,
        hal: HalClient,
        ingest: ChunkReceiveBuffer,
        policies: PolicyTable,
        config: Optional[LoopConfig] = None,
        snapshot_publisher: Optional[Publisher] = None,
        monitor_publisher: Optional[Publisher] = None,
    ) -> None:
        self.cfg = config or LoopConfig()
        self.hal = hal
        self.ingest = ingest
        self.policies = policies
        self.snapshot_tx = snapshot_publisher
        # 제어에는 관여하지 않는 관찰용 통로. HAL 로 내보낸 값을 그대로 흘려보낸다.
        self.monitor_tx = monitor_publisher
        self.tick_count = 0

        self.history = PoseHistory()
        self.registry = SnapshotRegistry()
        self.latency = LatencyMonitor()
        self.mode = ModeMachine(self.cfg.mode)

        base_policy = policies.get(self.cfg.default_policy_id)
        self.blender = OffsetBlender(
            tau_s=base_policy.decay_tau_ms * 1e-3,
            mode=base_policy.blend_mode,
            max_corr_speed=base_policy.max_corr_speed,
            max_corr_ang_speed=base_policy.max_corr_ang_speed,
        )
        self.rate_scaler = RateScaler(t_low_s=self.cfg.mode.t_low_s)
        self.player = SequencePlayer(self.blender, self.rate_scaler)
        self.anchor = AnchorResolver(self.history, self.registry)
        self.validator: ChunkValidator = ingest.validator
        # 검증의 스텝 한계를 리미터 한계와 맞춘다 (wind-up 방지)
        self.validator.v_max = float(self.cfg.limiter.get("v_max", 0.30))
        self.validator.w_max = float(self.cfg.limiter.get("w_max", 2.0))
        self.snapshots = SnapshotPublisher(
            self.player,
            self.latency,
            self.registry,
            period_ns=self.cfg.snapshot_period_ns,
            commit_dt_ns=self.cfg.commit_dt_ns,
        )

        self.filter = PoseOneEuro()
        self.admittance = Admittance(self.cfg.admittance)
        self.limiter = PoseRateLimiter(**self.cfg.limiter)

        self.metrics = MetricsCollector(MetricsConfig(period_ns=self.cfg.period_ns))
        self.log = TelemetryLog()
        self.events: Dict[str, int] = {}
        # 청크가 채택되어 궤적이 예약될 때 호출된다 (시각화/디버깅용).
        #   on_track_accepted(track, now_ns, skipped_steps)
        self.on_track_accepted = None
        self.last_reject = ""   # 모니터 표시용: 마지막 거부 사유
        self.caps = None            # hal.capabilities() 결과
        self.hal_note = ""          # HAL 이 보고한 마지막 이상 사유
        self._hal_bad = 0           # 연속 ok=False 횟수
        self._last_meas_t_ns = -1
        self._stale_ticks = 0
        self.active_policy_id = self.cfg.default_policy_id
        self._started = False

    # ------------------------------------------------------------------
    def _event(self, name: str) -> str:
        self.events[name] = self.events.get(name, 0) + 1
        self.metrics.note_event(name)
        if name.startswith(("track_reject", "anchor_fail", "chunk_dropped")):
            self.last_reject = name.split(":")[-1]
        return name

    def setup(self, now_ns: int) -> None:
        if self.cfg.apply_capabilities:
            self.apply_capabilities(self.hal.capabilities())
        state = self.hal.read_state(now_ns)
        self.history.push(now_ns, state.pose)
        self.player.hold_pose(state.pose, eef=0)
        self.filter.reset(state.pose)
        self.limiter.reset(state.pose)
        self._started = True

    # ------------------------------------------------------------------
    def apply_capabilities(self, caps) -> None:
        """로봇 사양을 제어 계층 설정에 반영한다.

        **항상 더 보수적인 쪽을 택한다.** config 가 0.5 m/s 라도 로봇이 0.2 m/s 면 0.2.
        작업공간도 교집합을 쓴다. 이렇게 해야 로봇을 바꿔 끼워도 제어 계층 설정을
        따로 고칠 필요가 없다.
        """
        self.caps = caps
        if caps is None:
            return
        # 속도/가속도 한계
        self.limiter.v_max = min(self.limiter.v_max, caps.v_max)
        self.limiter.a_max = min(self.limiter.a_max, caps.a_max)
        self.limiter.w_max = min(self.limiter.w_max, caps.w_max)
        self.limiter.alpha_max = min(self.limiter.alpha_max, caps.alpha_max)
        # 검증의 스텝 한계도 같이 (wind-up 방지: 스텝 한계 <= v_max * dt)
        self.validator.v_max = self.limiter.v_max
        self.validator.w_max = self.limiter.w_max
        # 작업공간은 교집합
        lo, hi = np.asarray(caps.workspace_min, float), np.asarray(caps.workspace_max, float)
        for pol in self.policies.policies.values():
            pol.workspace_min = tuple(np.maximum(np.asarray(pol.workspace_min, float), lo))
            pol.workspace_max = tuple(np.minimum(np.asarray(pol.workspace_max, float), hi))
        # 로봇이 못 맞추는 회전 성분은 수신 단계에서 걷어낸다 (5축 로봇 등)
        self.validator.orientation = caps.orientation
        if caps.orientation != "full":
            self._event(f"orientation_limited:{caps.orientation}")
        # 힘 추정이 없으면 Admittance 는 켤 수 없다
        if not caps.supports_force and self.admittance.p.enabled:
            self.admittance.p.enabled = False
            self._event("admittance_disabled:no_force_sensor")
        # 로봇이 감당 못 하는 주기면 알린다 (제어는 계속하되 기록을 남긴다)
        if caps.control_period_ns > self.cfg.period_ns:
            self._event("hal_slower_than_loop")
        if caps.control_mode != "pose":
            self._event(f"hal_unsupported_mode:{caps.control_mode}")

    def _check_hal_health(self, now_ns: int, state) -> None:
        """통신 단절 / 서보 에러를 FAULT 로 올린다.

        한 틱 튀는 것으로 멈추면 안 되고, 계속 이상하면 반드시 멈춰야 한다.
        그래서 '연속 N회' 기준을 쓴다.
        """
        if not state.ok:
            self._hal_bad += 1
            self.hal_note = state.note or "not_ok"
            if self._hal_bad >= self.cfg.hal_fault_after and self.mode.mode != ControlMode.FAULT:
                self.mode.force_fault(now_ns)
                self._event(f"hal_fault:{self.hal_note}")
        else:
            self._hal_bad = 0

        # 측정 시각이 멈춰 있으면 HAL 이 갱신을 못 하고 있는 것이다
        if self.cfg.hal_stale_after_ms > 0:
            if state.t_ns == self._last_meas_t_ns:
                self._stale_ticks += 1
                limit = self.cfg.hal_stale_after_ms * 1e6 / self.cfg.period_ns
                if self._stale_ticks > limit and self.mode.mode != ControlMode.FAULT:
                    self.hal_note = "state_stale"
                    self.mode.force_fault(now_ns)
                    self._event("hal_fault:state_stale")
            else:
                self._stale_ticks = 0
            self._last_meas_t_ns = state.t_ns

    def resume(self, now_ns: int) -> bool:
        """FAULT 해제 (사람이 확인한 뒤). 현재 측정 pose 에서 다시 시작한다."""
        if self.mode.mode != ControlMode.FAULT:
            return False
        state = self.hal.read_state(now_ns)
        # 유지 목표를 먼저 현재 측정 pose 로 옮긴다. HAL 이 IK 실패처럼 '이 목표로는 못 간다'는
        # 이유로 ok=False 를 내고 있었다면, FAULT 동안 계속 보내던 그 목표가 원인이다.
        # 목표를 바꾸지 않으면 HAL 이 영원히 ok=True 가 되지 않아 복귀할 수 없다.
        self.player.drop_pending()
        self.player.track = None
        self.player.hold_pose(state.pose, eef=0)
        self.blender.reset()
        self.filter.reset(state.pose)
        self.limiter.reset(state.pose)
        if not state.ok:
            return False  # FAULT 유지. HAL 이 새 목표를 처리해 ok 가 되면 다시 부른다
        self.mode.clear_fault(now_ns)
        self._hal_bad = 0
        self._stale_ticks = 0
        self._event("resumed")
        return True

    # ------------------------------------------------------------------
    def _handle_new_chunk(self, now_ns: int) -> str:
        chunk = self.ingest.poll()
        if chunk is None:
            return ""
        if self.mode.mode == ControlMode.FAULT:
            return self._event("chunk_dropped_fault")

        self.latency.push(chunk.t_obs_ns, chunk.t_recv_ns or now_ns)
        self.metrics.note_chunk_arrival(chunk.t_obs_ns, chunk.t_recv_ns or now_ns)
        policy = self.policies.get(chunk.policy_id)

        res = self.anchor.resolve(chunk, now_ns, policy, self.mode.epoch, self.player.cmd_pose)
        if not res.ok or res.pose is None:
            return self._event(f"anchor_fail:{res.reason}")

        track = ChunkTrack(chunk, res.pose, res.time_ns, anchor_eef=self.player.cmd_eef)
        verdict = self.validator.check_track(track, now_ns, policy, self.player.cmd_pose)
        if not verdict.ok:
            return self._event(f"track_reject:{verdict.reason}")

        # 정책에 맞춰 블렌더를 갱신 (정책은 청크마다 바뀔 수 있다)
        self.blender.mode = policy.blend_mode
        self.blender.tau_s = policy.decay_tau_ms * 1e-3
        self.blender.max_corr_speed = policy.max_corr_speed
        self.blender.max_corr_ang_speed = policy.max_corr_ang_speed

        # 채택된 청크의 정책만 현재 정책이 된다 (거부된 청크가 safe_eef 를 바꾸면 안 된다)
        self.active_policy_id = chunk.policy_id
        self.player.schedule(track, now_ns)
        if res.reanchored:
            self._event(f"reanchored:{res.reason}")
        skipped = self.player.skipped_steps(track, now_ns)
        if skipped >= 1.0:
            self._event("skipped_steps")
        if self.on_track_accepted is not None:
            self.on_track_accepted(track, now_ns, skipped)
        if self.monitor_tx is not None:
            # 청크 하나가 통째로 모니터로 간다. t_obs(추론 시작 시각)와 anchor 가 함께 실려
            # "AI 가 언제 어디를 보고 만든 명령인지" 를 그림에 찍을 수 있다.
            self.monitor_tx.send(encode(chunk_frame(track, chunk, now_ns, skipped, res.pose)))
        return self._event("chunk_accepted")

    # ------------------------------------------------------------------
    def _publish_state(self, now_ns, mode, target, measured, play, eef, filt_mm, adm_mm) -> None:
        """각 모듈이 '지금 넘기고 있는 값'을 한 프레임에 담아 내보낸다."""
        err_p, _ = pose_minus(target, measured)
        trk = self.player.track
        recv, dropped = self.ingest.mailbox_stats
        # 검증은 2단계(메시지 자체 / anchor 붙인 뒤)라 validator.stats 는 한 청크를 두 번 센다.
        # 모니터에는 '청크 단위'로 보이는 숫자를 준다.
        accepted = self.events.get("chunk_accepted", 0)
        rejected = sum(self.ingest.stats.rejected.values()) + sum(
            v for k, v in self.events.items() if k.startswith(("track_reject", "anchor_fail"))
        )
        self.monitor_tx.send(encode(state_frame(
            tick=self.tick_count,
            t_ns=now_ns,
            # --- HAL 로 나가는 값 ---
            target=pose_to_list(target),
            measured=pose_to_list(measured),
            eef=int(eef),
            err_mm=round(float(np.linalg.norm(err_p)) * 1e3, 4),
            # --- 상태기계 ---
            mode=int(mode),
            epoch=int(self.mode.epoch),
            # --- 수신 버퍼 / 검증 ---
            rx_recv=int(recv),
            rx_dropped=int(dropped),
            rx_accepted=int(accepted),
            rx_rejected=int(rejected),
            rx_last_reject=self.last_reject,
            # --- 궤적 / 재생 ---
            seq=int(trk.seq_id) if trk else 0,
            phase=round(trk.phase(self.player.play_t_ns), 2) if trk else 0.0,
            n_steps=int(trk.n) if trk else 0,
            remaining_s=round(play.remaining_s, 3),
            rate=round(play.rate, 3),
            # --- 블렌딩 ---
            off_mm=round(self.blender.offset_norm[0] * 1e3, 4),
            off_deg=round(self.blender.offset_norm[1] * 180 / np.pi, 3),
            blend_mode=self.blender.mode,
            tau_ms=round(self.blender.tau_s * 1e3, 1),
            # --- 신호처리 / 컴플라이언스 / 리미터 ---
            filt_mm=round(filt_mm, 4),
            adm_mm=round(adm_mm, 4),
            adm_on=bool(self.admittance.p.enabled),
            clamped=int(self.limiter.n_clamped),
            # --- 지연 추정 (AI 계층으로 되돌리는 값) ---
            lat_ema_ms=round(self.latency.ema_ms, 1),
            lat_p95_ms=round(self.latency.p95_ms, 1),
            lat_jit_ms=round(self.latency.jitter_ms, 1),
            n_switch=int(self.player.n_switch),
            hal_name=(self.caps.name if self.caps else ""),
            hal_ok=(self._hal_bad == 0),
            hal_note=self.hal_note,
            perf=self.metrics.live(),
        )))

    # ------------------------------------------------------------------
    def tick(self, now_ns: int) -> TickLog:
        dt = self.cfg.period_ns * NS
        t_compute0 = time.perf_counter_ns()
        self.metrics.note_cycle(now_ns)
        if not self._started:
            self.setup(now_ns)

        # 1. 상태 읽기
        state = self.hal.read_state(now_ns)
        self.history.push(now_ns, state.pose)
        self._check_hal_health(now_ns, state)

        # 2. 새 청크 처리
        event = self._handle_new_chunk(now_ns)

        # 3. 재생 (이전 틱의 모드로 freeze 여부 결정)
        play = self.player.tick(now_ns, dt, freeze=self.mode.frozen)

        # 4. 상태기계
        mode = self.mode.update(now_ns, play.has_track, play.remaining_s, play.rate)
        self.metrics.note_mode(int(mode), dt)
        # 반영 지연 / End-to-End: '도착'이 아니라 **실제로 전환한 시점**을 기준으로 잰다.
        # 약속(commit) 구간이 남아 일부러 기다렸다면 그 대기도 지연에 포함되어야 한다.
        if play.switched and self.player.track is not None:
            trk = self.player.track
            self.metrics.note_apply(trk.t_obs_ns, trk.t_recv_ns, now_ns)

        # 5~7. 필터 -> Admittance -> 리미터
        target = play.pose
        filt_delta_mm = 0.0
        if self.cfg.filter_enabled:
            self.filter.set_jitter(self.latency.jitter_ms)
            filtered = self.filter.filter(target, dt)
            filt_delta_mm = float(np.linalg.norm(filtered.p - target.p)) * 1e3
            target = filtered
        target = self.admittance.apply(target, state.wrench, dt)
        adm_mm = float(np.linalg.norm(self.admittance.e[:3])) * 1e3
        clamped_before = self.limiter.n_clamped
        target = self.limiter.apply(target, dt)

        # EEF: 움직이지 않는 상태에서는 안전값으로 강제 (펌프 OFF)
        policy = self.policies.get(self.active_policy_id)
        eef = play.eef if self.mode.is_moving else policy.safe_eef

        # 리미터가 실제로 잘랐을 때만 재생기를 최종 명령에 맞춘다.
        #
        # 하류 단계(필터/Admittance)를 무조건 되먹이면 안 된다. 그 단계들의 지연이
        # 블렌더 reseed(전환마다 30ms 주기)의 되먹임 경로에 들어가면, 블렌더가 쌓은
        # 속도가 매번 '지연된 값'으로 리셋되어 명령이 목표를 영영 따라잡지 못한다.
        # (필터 시정수 80ms > 전환 주기 33ms 였을 때 실제로 재생 속도가 1/20 로 죽었다.)
        # 재생기는 자기 출력을 기준으로 두고, 리미터가 포화됐을 때만 현실과 동기화한다.
        if self.limiter.n_clamped != clamped_before:
            v, w = self.limiter.velocity
            self.player.sync_cmd(target, v, w)

        # 8. HAL 송신
        self.hal.send_target(now_ns, target, eef)

        # 8b. 같은 값을 모니터로도 흘려보낸다 (관찰용, 제어에는 영향 없음)
        self.tick_count += 1
        if self.monitor_tx is not None and self.cfg.monitor_decim > 0 and (
            self.tick_count % self.cfg.monitor_decim == 0
        ):
            self._publish_state(now_ns, mode, target, state.pose, play, eef, filt_delta_mm, adm_mm)

        # 9. 스냅샷 발행
        if self.snapshots.due(now_ns):
            snap = self.snapshots.build(now_ns, state.pose, mode, self.mode.epoch)
            if self.snapshot_tx is not None:
                self.snapshot_tx.send(encode_snapshot(snap))

        # 로깅
        err_p, _ = pose_minus(target, state.pose)
        off_p, off_w = self.blender.offset_norm
        cmd_r = log_so3(target.q)
        meas_r = log_so3(state.pose.q)
        tgt_r = log_so3(play.pose.q)
        row = TickLog(
            t_ns=now_ns,
            mode=int(mode),
            rate=play.rate,
            remaining_s=play.remaining_s,
            cmd_x=float(target.p[0]),
            cmd_y=float(target.p[1]),
            cmd_z=float(target.p[2]),
            cmd_rx=float(cmd_r[0]),
            cmd_ry=float(cmd_r[1]),
            cmd_rz=float(cmd_r[2]),
            tgt_x=float(play.pose.p[0]),
            tgt_y=float(play.pose.p[1]),
            tgt_z=float(play.pose.p[2]),
            tgt_rz=float(tgt_r[2]),
            meas_x=float(state.pose.p[0]),
            meas_y=float(state.pose.p[1]),
            meas_z=float(state.pose.p[2]),
            meas_rx=float(meas_r[0]),
            meas_ry=float(meas_r[1]),
            meas_rz=float(meas_r[2]),
            track_err_m=float(np.linalg.norm(err_p)),
            offset_m=off_p,
            offset_rad=off_w,
            eef=int(eef),
            seq_id=self.player.track.seq_id if self.player.track else 0,
            switched=int(play.switched),
            event=event,
        )
        if self.cfg.log_enabled:
            self.log.add(row)
        self.metrics.note_compute(time.perf_counter_ns() - t_compute0)
        return row

    # ------------------------------------------------------------------
    def run(self, clock, duration_s: float) -> None:
        now = clock.start()
        self.setup(now)
        n = int(duration_s / clock.period_s)
        for _ in range(n):
            now = clock.wait_next()
            self.tick(now)

    def report(self) -> str:
        lines = [
            f"mode={self.mode.mode.name} epoch={self.mode.epoch}",
            f"ingest: {self.ingest.stats}",
            f"mailbox(received, overwritten)={self.ingest.mailbox_stats}",
            f"validator rejected={self.validator.stats.rejected}",
            f"latency: ema={self.latency.ema_ms:.1f}ms p95={self.latency.p95_ms:.1f}ms "
            f"jitter={self.latency.jitter_ms:.1f}ms",
            f"events={self.events}",
            f"limiter clamped ticks={self.limiter.n_clamped}",
            f"telemetry={self.log.summary()}",
        ]
        return "\n".join(lines)
