#include "ctl/loop/fast_loop.hpp"

namespace ctl {

namespace {
constexpr double kNs = 1e-9;
}

FastLoop::FastLoop(HalClient& hal, const FastConfig& cfg) noexcept
    : hal_(hal),
      cfg_(cfg),
      dt_s_(static_cast<double>(cfg.period_ns) * kNs),
      mode_(cfg.mode),
      blender_(cfg.blend_tau_s, cfg.blend_mode, cfg.max_corr_speed, cfg.max_corr_ang_speed),
      rate_(cfg.rate_t_low_s, cfg.rate_ramp_up_s, cfg.rate_ramp_down_s, cfg.rate_t_exhausted_s),
      player_(blender_, rate_),
      filter_(cfg.filter.min_cutoff_pos, cfg.filter.beta_pos, cfg.filter.min_cutoff_rot, cfg.filter.beta_rot),
      admittance_(cfg.admittance),
      limiter_(cfg.limiter.v_max, cfg.limiter.a_max, cfg.limiter.w_max, cfg.limiter.alpha_max),
      safe_eef_(cfg.safe_eef)
{
    filter_.pos.d_cutoff = cfg.filter.d_cutoff;
    filter_.rot.d_cutoff = cfg.filter.d_cutoff;
}

void FastLoop::setup(std::int64_t now_ns) noexcept
{
    const RobotState state = hal_.read_state(now_ns);
    history_.push(now_ns, state.pose);
    player_.hold_pose(state.pose, 0);
    filter_.reset(state.pose);
    limiter_.reset(state.pose);
    started_ = true;
}

// ----------------------------------------------------------------------
// 통신 단절 / 서보 에러를 FAULT 로 올린다. 한 틱 튀는 것으로는 멈추지 않는다 ('연속 N회').
void FastLoop::check_hal_health(std::int64_t now_ns, const RobotState& state) noexcept
{
    if (!state.ok) {
        ++hal_bad_;
        if (hal_bad_ >= cfg_.hal_fault_after && mode_.mode != ControlMode::Fault) mode_.force_fault(now_ns);
    } else {
        hal_bad_ = 0;
    }

    // 측정 시각이 멈춰 있으면 HAL 이 갱신을 못 하고 있는 것이다
    if (cfg_.hal_stale_after_ms > 0) {
        if (state.t_ns == last_meas_t_ns_) {
            ++stale_ticks_;
            const double limit = cfg_.hal_stale_after_ms * 1e6 / static_cast<double>(cfg_.period_ns);
            if (stale_ticks_ > limit && mode_.mode != ControlMode::Fault) mode_.force_fault(now_ns);
        } else {
            stale_ticks_ = 0;
        }
        last_meas_t_ns_ = state.t_ns;
    }
}

bool FastLoop::resume(std::int64_t now_ns) noexcept
{
    if (mode_.mode != ControlMode::Fault) return false;
    const RobotState state = hal_.read_state(now_ns);
    // 유지 목표를 먼저 현재 측정 pose 로 옮긴다. HAL 이 IK 실패처럼 '이 목표로는 못 간다'는 이유로
    // ok=false 를 내고 있었다면, FAULT 동안 계속 보내던 그 목표가 원인이다. 목표를 바꾸지 않으면
    // HAL 이 영원히 ok=true 가 되지 않아 복귀할 수 없다.
    player_.drop_pending();
    player_.drop_track();
    player_.hold_pose(state.pose, 0);
    blender_.reset();
    filter_.reset(state.pose);
    limiter_.reset(state.pose);
    if (!state.ok) return false;  // FAULT 유지. HAL 이 새 목표를 처리해 ok 가 되면 다시 부른다
    mode_.clear_fault(now_ns);
    hal_bad_ = 0;
    stale_ticks_ = 0;
    min_plan_epoch_ = mode_.epoch;
    return true;
}

// ----------------------------------------------------------------------
bool FastLoop::accept_plan(const TrackPlan& plan) noexcept
{
    if (mode_.mode == ControlMode::Fault || plan.epoch < min_plan_epoch_ || plan.n == 0 || plan.n > kMaxSteps ||
        plan.dt_ns <= 0) {
        ++plans_dropped_;
        return false;
    }
    // 정책에 맞춰 블렌더를 갱신 (정책은 궤적마다 바뀔 수 있다). 전환 전이라도 바로 적용된다.
    blender_.mode = plan.blend_mode;
    blender_.tau_s = plan.tau_s;
    blender_.max_corr_speed = plan.max_corr_speed;
    blender_.max_corr_ang_speed = plan.max_corr_ang_speed;
    safe_eef_ = plan.safe_eef;
    player_.schedule(plan);
    ++plans_accepted_;
    return true;
}

TickResult FastLoop::tick(std::int64_t now_ns, const TrackPlan* plan) noexcept
{
    if (!started_) setup(now_ns);
    TickResult r;

    // 1. 상태 읽기
    const RobotState state = hal_.read_state(now_ns);
    history_.push(now_ns, state.pose);
    check_hal_health(now_ns, state);
    r.measured = state.pose;

    // 2. 새 궤적
    if (plan != nullptr) {
        r.plan_accepted = accept_plan(*plan);
        r.plan_dropped = !r.plan_accepted;
    }

    // 3. 재생 (이전 틱의 모드로 freeze 여부 결정)
    r.play = player_.tick(now_ns, dt_s_, mode_.frozen());

    // 4. 상태기계
    r.mode = mode_.update(now_ns, r.play.has_track, r.play.remaining_s, r.play.rate);

    // 5~7. 필터 -> Admittance -> 리미터
    Pose target = r.play.pose;
    if (cfg_.filter_enabled) {
        filter_.set_jitter(jitter_ms_);
        const Pose filtered = filter_.filter(target, dt_s_);
        r.filt_mm = norm(filtered.p - target.p) * 1e3;
        target = filtered;
    }
    r.filtered = target;
    target = admittance_.apply(target, state.wrench, dt_s_);
    r.adm_mm = admittance_.offset_norm_p() * 1e3;
    const std::uint64_t clamped_before = limiter_.n_clamped;
    target = limiter_.apply(target, dt_s_);

    // EEF: 움직이지 않는 상태에서는 안전값으로 강제 (펌프 OFF)
    const int eef = mode_.is_moving() ? r.play.eef : safe_eef_;

    // 리미터가 실제로 잘랐을 때만 재생기를 최종 명령에 맞춘다.
    // 필터 지연까지 무조건 되먹이면 블렌더 reseed 가 매번 지연된 값으로 리셋되어 추종이 죽는다.
    if (limiter_.n_clamped != clamped_before) {
        player_.sync_cmd(target, limiter_.lin_velocity(), limiter_.ang_velocity());
    }

    // 8. HAL 송신
    hal_.send_target(now_ns, target, eef);

    ++tick_count_;
    r.target = target;
    r.eef = eef;
    r.epoch = mode_.epoch;
    return r;
}

}  // namespace ctl
