"""No automatic end-stop search. All raw positions are in the existing motor frame."""

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import threading
import time

DEFAULT_SAFE_STEP = 5
TELEOP_STEP = 200
MAX_MANUAL_STEP = 200
MIN_MARGIN = 0
# This STS3215 stopped five encoder ticks short of a 30-tick goal while
# reporting Moving=0, velocity=0, current=0, and Status=0.  Treat that small
# no-load deadband as settled only when the shaft actually made progress.
POSITION_TOLERANCE = 10
TRACKING_STALL_TIMEOUT = 0.8
FINGERPRINT_REGISTERS = (
    "ID", "Model_Number", "Firmware_Major_Version", "Firmware_Minor_Version",
    "Operating_Mode", "Homing_Offset", "Phase", "Angular_Resolution",
    "Min_Position_Limit", "Max_Position_Limit",
)


class SafetyError(RuntimeError):
    pass


def finite(value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise SafetyError("NaN/Inf command rejected")
    return value


def raw_tick(value: int) -> int:
    if type(value) is not int or not 0 <= value <= 4095:
        raise SafetyError(f"Not a single-turn raw tick: {value!r}. No wrap/re-homing is permitted.")
    return value


@dataclass(frozen=True)
class Profile:
    schema: int
    robot_id: str
    port_identity: str
    fingerprint: dict[str, int]
    measured_open: int
    measured_closed: int
    margin: int = 10

    def __post_init__(self):
        if self.schema != 1 or not self.robot_id or not self.port_identity:
            raise SafetyError("Invalid profile identity/schema")
        raw_tick(self.measured_open)
        raw_tick(self.measured_closed)
        if type(self.margin) is not int or self.margin < MIN_MARGIN:
            raise SafetyError("margin must be a non-negative integer")
        if abs(self.measured_open - self.measured_closed) <= 2 * self.margin + MIN_MARGIN:
            raise SafetyError("Measured travel is too short for both safety margins")
        if set(self.fingerprint) != set(FINGERPRINT_REGISTERS):
            raise SafetyError("Incomplete motor configuration fingerprint")
        validate_fingerprint(self.fingerprint)
        lo, hi = self.fingerprint["Min_Position_Limit"], self.fingerprint["Max_Position_Limit"]
        if not lo <= min(self.measured_open, self.measured_closed) < max(
            self.measured_open, self.measured_closed
        ) <= hi:
            raise SafetyError("Measured endpoints exceed existing motor position limits")

    @property
    def close_sign(self) -> int:
        return 1 if self.measured_closed > self.measured_open else -1

    @property
    def open_raw(self) -> int:
        return self.measured_open + self.close_sign * self.margin

    @property
    def closed_raw(self) -> int:
        return self.measured_closed - self.close_sign * self.margin

    @property
    def bounds(self) -> tuple[int, int]:
        return min(self.open_raw, self.closed_raw), max(self.open_raw, self.closed_raw)

    def check_position(self, raw: int) -> int:
        raw_tick(raw)
        if not self.bounds[0] <= raw <= self.bounds[1]:
            raise SafetyError(f"raw={raw} outside usable bounds {self.bounds}; manually jog inward first")
        return raw

    def to_raw(self, percent_open: float) -> int:
        fraction = min(100.0, max(0.0, finite(percent_open))) / 100
        return round(self.closed_raw + fraction * (self.open_raw - self.closed_raw))

    def to_percent(self, raw: int) -> float:
        self.check_position(raw)
        return 100.0 * (raw - self.closed_raw) / (self.open_raw - self.closed_raw)

    def save_new(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Refuse to overwrite a previously measured profile, including via a symlink.
        with path.open("x", encoding="utf-8") as stream:
            json.dump(asdict(self), stream, indent=2, ensure_ascii=False)
            stream.write("\n")

    @classmethod
    def load(cls, path: Path) -> "Profile":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def port_identity(port: str) -> str:
    from serial.tools.list_ports import comports

    for device in comports():
        if os.path.realpath(device.device) == os.path.realpath(port) and device.serial_number:
            return f"usb:{device.vid}:{device.pid}:{device.serial_number}"
    # No claim that a ttyUSB number identifies a physical robot.
    return f"unverified-port:{os.path.realpath(port)}"


def validate_fingerprint(fp: dict[str, int]) -> None:
    if fp["ID"] != 6 or fp["Operating_Mode"] != 0:
        raise SafetyError("Requires gripper ID=6 in POSITION mode (0); will NOT change motor mode")
    if fp["Phase"] & 0x10:
        raise SafetyError("Extended/signed feedback phase detected; will NOT change Phase or re-home")
    lo, hi = raw_tick(fp["Min_Position_Limit"]), raw_tick(fp["Max_Position_Limit"])
    if lo >= hi:
        raise SafetyError("Motor position limits disabled/invalid; inspect unloaded hardware first")


class Gripper:
    """Only addresses motor 6. EEPROM, offsets, phase, and ID are never written.

    The caller must hold this same lock for any arm operations on the shared bus.
    A small raw target is NOT proof that an unknown physical position is safe.
    """

    def __init__(self, bus, *, torque_limit: int = 500, max_step: int = DEFAULT_SAFE_STEP, lock=None):
        if type(torque_limit) is not int or not 1 <= torque_limit <= 500:
            raise SafetyError("Torque_Limit must be 1..500 (register units); not a certified force limit")
        if type(max_step) is not int or not 1 <= max_step <= MAX_MANUAL_STEP:
            raise SafetyError(f"max_step must be 1..{MAX_MANUAL_STEP} raw ticks")
        self.bus = bus
        self.torque_limit = torque_limit
        self.max_step = max_step
        self.lock = lock or threading.RLock()
        self.armed = False
        self.fault = None
        self._snapshot = None
        self._last_goal = None
        self._last_tick = 0.0
        self._tracking_position = None
        self._tracking_progress_at = 0.0
        self._stop = threading.Event()
        self._watchdog = None

    def read(self, name: str) -> int:
        return int(self.bus.read(name, "gripper", normalize=False, num_retry=0))

    def write(self, name: str, value: int) -> None:
        self.bus.write(name, "gripper", int(value), normalize=False, num_retry=0)

    def fingerprint(self) -> dict[str, int]:
        with self.lock:
            return {name: self.read(name) for name in FINGERPRINT_REGISTERS}

    def inspect(self) -> dict:
        with self.lock:
            return {**self.fingerprint(), **{
                name: self.read(name) for name in (
                    "Present_Position", "Goal_Position", "Torque_Enable", "Torque_Limit",
                    "Goal_Velocity", "Goal_Time", "Acceleration", "Moving", "Present_Velocity",
                    "Present_Current", "Present_Load", "Present_Voltage", "Present_Temperature", "Status",
                    "P_Coefficient", "I_Coefficient", "D_Coefficient", "Minimum_Startup_Force",
                    "CW_Dead_Zone", "CCW_Dead_Zone", "Max_Torque_Limit", "Protection_Current",
                    "Protective_Torque", "Protection_Time", "Overload_Torque", "Lock",
                )
            }}

    def position(self) -> int:
        with self.lock:
            return raw_tick(self.read("Present_Position"))

    def verify(self, profile: Profile, robot_id: str, identity: str) -> int:
        with self.lock:
            if (profile.robot_id, profile.port_identity) != (robot_id, identity):
                raise SafetyError("Profile belongs to a different robot/USB port")
            if self.fingerprint() != profile.fingerprint:
                raise SafetyError("Motor configuration changed since measurement; measure again")
            return profile.check_position(self.position())

    def arm(self, bounds: tuple[int, int]) -> None:
        with self.lock:
            if self.fault:
                raise SafetyError(f"Latched fault; restart and inspect: {self.fault}")
            if self.armed:
                raise SafetyError("Already armed")
            fp = self.fingerprint()
            validate_fingerprint(fp)
            if self.read("Torque_Enable") != 0:
                raise SafetyError("Torque is already ON. Stop other controllers; use explicit 'off' first")
            current = self.position()
            if not bounds[0] <= current <= bounds[1]:
                raise SafetyError(f"Current position {current} outside {bounds}")
            if self.read("Status") != 0 or abs(self.read("Present_Velocity")) != 0:
                raise SafetyError("Motor is moving or reports an error; arming refused")
            self._snapshot = {name: self.read(name) for name in (
                "Torque_Limit", "Goal_Velocity", "Goal_Time", "Acceleration", "Lock",
            )}
            self._session_fingerprint = fp
            self._bounds = bounds
            try:
                # SRAM only. Zero speed can mean unlimited speed, so do not use it.
                self.write("Torque_Limit", min(self.torque_limit, self._snapshot["Torque_Limit"], fp_limit(self)))
                self.write("Goal_Velocity", 50)
                self.write("Goal_Time", 0)
                self.write("Acceleration", 5)
                # Seed a fresh hold target BEFORE torque; never activate an old goal.
                self.write("Goal_Position", current)
                if self.position() != current or self.read("Goal_Position") != current:
                    raise SafetyError("Position changed while arming; retry only after it is stationary")
                self._last_goal = current
                self._last_tick = time.monotonic()
                self._tracking_position = current
                self._tracking_progress_at = self._last_tick
                self.armed = True  # Set before write so an uncertain write is still cleaned up.
                # Match the known-working LeRobot/Feetech activation path used by
                # Minje0420/actioncam-vio: Torque_Enable followed by Lock=1.
                self.bus.enable_torque("gripper", num_retry=0)
            except BaseException:
                self.disarm()
                raise

    def disarm(self) -> None:
        with self.lock:
            # Never restore an old goal or re-enable torque on cleanup.
            self.armed = False
            self.write("Torque_Enable", 0)
            if self._snapshot is not None:
                if self.read("Torque_Enable") != 0:
                    raise SafetyError("Cannot confirm torque OFF; CUT MOTOR POWER")
                for name, value in self._snapshot.items():
                    self.write(name, value)
                self._snapshot = None

    def fail(self, message: str):
        self.fault = message
        try:
            self.disarm()
        except Exception as exc:
            raise SafetyError(f"{message}; torque-off failed: {exc}. CUT MOTOR POWER") from exc
        raise SafetyError(message)

    def move(self, target: int) -> int:
        with self.lock:
            try:
                if not self.armed or self.fault:
                    raise SafetyError("Not armed or watchdog faulted")
                raw_tick(target)
                if self.fingerprint() != self._session_fingerprint:
                    raise SafetyError("Motor frame/limits changed while armed")
                if self.read("Status") != 0 or self.read("Torque_Enable") != 1:
                    raise SafetyError("Motor fault or torque unexpectedly disabled")
                if self.read("Goal_Position") != self._last_goal:
                    raise SafetyError("Goal register changed outside this controller")
                current = self.position()
                lo, hi = self._bounds
                if not lo <= current <= hi or not lo <= target <= hi:
                    raise SafetyError(f"Out of bounds: current={current}, target={target}, allowed={self._bounds}")
                if abs(current - self._last_goal) > 1:
                    raise SafetyError("Motor drifted or previous goal was not reached")
                if abs(target - current) > self.max_step or abs(target - self._last_goal) > self.max_step:
                    raise SafetyError(f"More than {self.max_step} raw ticks in one command is forbidden")
                if target == self._last_goal:
                    self._last_tick = time.monotonic()
                    return current
                # No accumulation after a stalled loop; manual mode is capped at 200.
                time.sleep(max(0.0, 0.1 - (time.monotonic() - self._last_tick)))
                self.write("Goal_Position", target)
                requested_distance = abs(target - current)
                # Larger manual moves on this mechanism consistently rest 5-6
                # ticks before the requested encoder goal.  Scale the accepted
                # resting gap with the command, while keeping 5-tick manual jog
                # strict (one tick) and requiring real progress in all cases.
                settle_tolerance = min(POSITION_TOLERANCE, max(1, requested_distance // 3))
                # Goal_Velocity remains conservative at 50.  A 200-tick manual
                # move legitimately needs longer than the old 30-tick timeout.
                deadline = time.monotonic() + max(0.8, requested_distance / 50.0 + 0.8)
                while True:
                    actual = self.position()
                    if not lo <= actual <= hi or not min(current, target) - 1 <= actual <= max(current, target) + 1:
                        raise SafetyError("Unexpected direction, wrap, or overshoot")
                    status = self.read("Status")
                    torque_enabled = self.read("Torque_Enable")
                    if status != 0 or torque_enabled != 1:
                        raise SafetyError("Motor error or torque disabled during motion")
                    moving = self.read("Moving")
                    progressed = abs(actual - current)
                    if abs(actual - target) <= settle_tolerance and progressed > 0 and moving == 0:
                        # Rebase the controller on the measured resting position.  Without
                        # this, a persistent five-tick deadband prevents the next small
                        # command from advancing beyond the previous unreachable goal.
                        if actual != target:
                            self.write("Goal_Position", actual)
                        break
                    if time.monotonic() >= deadline:
                        velocity = self.read("Present_Velocity")
                        motor_current = self.read("Present_Current")
                        load = self.read("Present_Load")
                        raise SafetyError(
                            f"{abs(target - current)}-tick move did not settle: "
                            f"start={current}, target={target}, actual={actual}, moving={moving}, "
                            f"velocity={velocity}, current={motor_current}, load={load}, "
                            f"torque_enabled={torque_enabled}, status={status}. "
                            "Possible stall; do not repeatedly retry or jump to full torque"
                        )
                    time.sleep(0.02)
                self._last_goal = actual
                self._last_tick = time.monotonic()
                return actual
            except Exception as exc:
                self.fail(str(exc))

    def command_percent(self, profile: Profile, percent: float) -> float:
        """Continuous teleop: update goals without waiting for exact settlement.

        Small resting errors are normal; they must not terminate the arm loop.
        A larger target that makes no progress still trips the stall timeout.
        Manual jog continues to use the blocking move() checks.
        """
        with self.lock:
            try:
                if not self.armed or self.fault:
                    raise SafetyError("Not armed or watchdog faulted")
                if self.fingerprint() != self._session_fingerprint:
                    raise SafetyError("Motor frame/limits changed while armed")
                if self.read("Status") != 0 or self.read("Torque_Enable") != 1:
                    raise SafetyError("Motor fault or torque unexpectedly disabled")
                if self.read("Goal_Position") != self._last_goal:
                    raise SafetyError("Goal register changed outside this controller")
                desired = profile.to_raw(percent)
                current = profile.check_position(self.position())
                if not self._bounds[0] <= current <= self._bounds[1]:
                    raise SafetyError("Position outside armed bounds")
                now = time.monotonic()
                previous = self._tracking_position
                if not (min(previous, self._last_goal) - POSITION_TOLERANCE <= current
                        <= max(previous, self._last_goal) + POSITION_TOLERANCE):
                    raise SafetyError("Unexpected direction, wrap, or overshoot")
                remaining = abs(current - self._last_goal)
                if remaining <= POSITION_TOLERANCE or current != previous:
                    self._tracking_progress_at = now
                elif now - self._tracking_progress_at >= TRACKING_STALL_TIMEOUT:
                    raise SafetyError(
                        f"Gripper tracking stalled: actual={current}, target={self._last_goal}; "
                        f"no progress for {TRACKING_STALL_TIMEOUT} s with error > {POSITION_TOLERANCE} raw"
                    )
                self._tracking_position = current
                # Bound both requested travel and remaining travel from the last goal.
                # Known 1000..4000 endpoints allow teleop to advance by at most
                # 200 raw per update; it still cannot jump across the full span.
                step = min(self.max_step, TELEOP_STEP)
                lo = max(current - step, self._last_goal - step, profile.bounds[0], self._bounds[0])
                hi = min(current + step, self._last_goal + step, profile.bounds[1], self._bounds[1])
                if lo > hi:
                    raise SafetyError("Tracking target cannot stay within the per-update travel bound")
                sent = max(lo, min(hi, desired))
                if sent != self._last_goal:
                    self.write("Goal_Position", sent)
                    self._last_goal = sent
                self._last_tick = now
                return profile.to_percent(sent)
            except Exception as exc:
                self.fail(str(exc))

    def start_watchdog(self) -> None:
        def watch():
            while not self._stop.wait(0.05):
                with self.lock:
                    if self.armed and time.monotonic() - self._last_tick > 0.5:
                        self.fault = "No teleop command for 0.5 s"
                        try:
                            self.disarm()
                        except Exception as exc:
                            self.fault += f"; torque-off FAILED: {exc}. CUT MOTOR POWER"
                            print(self.fault, flush=True)
        self._stop.clear()
        self._watchdog = threading.Thread(target=watch, daemon=True, name="gripper-watchdog")
        self._watchdog.start()

    def close_watchdog(self) -> None:
        self._stop.set()
        if self._watchdog:
            self._watchdog.join(timeout=2)


def fp_limit(gripper: Gripper) -> int:
    limit = gripper.read("Max_Torque_Limit")
    if limit <= 0 or gripper._snapshot["Torque_Limit"] <= 0:
        raise SafetyError("Existing torque limit is zero; will not increase it automatically")
    return limit


class Exploration:
    """Human-directed unknown-range discovery; never go beyond the starting open side."""

    def __init__(self, start: int, closing_sign: int, motor_bounds: tuple[int, int]):
        raw_tick(start)
        if closing_sign not in (-1, 1):
            raise SafetyError("Closing direction must be explicitly selected")
        self.sign = closing_sign
        self.start = start
        self.furthest = start
        self.motor_bounds = motor_bounds

    def target(
        self,
        current: int,
        closing: bool,
        step: int = DEFAULT_SAFE_STEP,
        *,
        allow_open_beyond_start: bool = False,
    ) -> int:
        if type(step) is not int or not 1 <= step <= MAX_MANUAL_STEP:
            raise SafetyError(f"Manual step must be 1..{MAX_MANUAL_STEP}")
        target = raw_tick(current + (self.sign if closing else -self.sign) * step)
        if not self.motor_bounds[0] <= target <= self.motor_bounds[1]:
            raise SafetyError("Existing motor position limit reached")
        if not allow_open_beyond_start and self.sign * (target - self.start) < 0:
            raise SafetyError("Opening beyond the START position is forbidden")
        if not closing and self.sign * (target - self.furthest) > 0:
            raise SafetyError("Cannot open from an unexplored position")
        return target

    def record(self, position: int) -> None:
        if self.sign * (position - self.furthest) > 0:
            self.furthest = position
