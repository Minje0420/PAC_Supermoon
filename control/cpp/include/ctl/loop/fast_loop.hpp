// 빠른 경로 1 kHz 루프. control_layer/loop/rt_loop.py 의 tick() 중 매 틱 도는 부분.
//
// 한 틱 (Python ControlLoop.tick 과 같은 순서)
//   1. HAL 상태 읽기 -> pose 이력 기록 -> HAL 이상 판정
//   2. 새 TrackPlan 이 있으면 예약 (검증·anchor 는 느린 경로가 이미 끝냈다)
//   3. 시퀀스 재생 (이전 틱의 모드로 freeze 여부 결정)
//   4. 상태기계
//   5~7. One-Euro -> Admittance -> 리미터 (리미터가 잘랐을 때만 재생기에 되먹임)
//   8. EEF 안전값 적용 후 HAL 송신
//
// 청크 수신·검증·anchor·스냅샷·모니터·metrics 는 여기 없다 (느린 경로).
// tick() 안에서는 할당·블로킹·예외가 없다.
#pragma once

#include "ctl/compliance/admittance.hpp"
#include "ctl/hal/hal.hpp"
#include "ctl/signal/limiter.hpp"
#include "ctl/signal/one_euro.hpp"
#include "ctl/state/mode.hpp"
#include "ctl/state/pose_history.hpp"
#include "ctl/trajectory/player.hpp"

#include <algorithm>
#include <cstdint>

namespace ctl {

struct LimiterParams {
    double v_max = 0.30, a_max = 3.0, w_max = 2.0, alpha_max = 20.0;
};

struct OneEuroParams {
    double min_cutoff_pos = 8.0, beta_pos = 0.03, min_cutoff_rot = 8.0, beta_rot = 0.03;
    double d_cutoff = 1.0;
};

struct FastConfig {
    std::int64_t period_ns = 1'000'000;
    ModeParams mode;
    // 재생 배율 (RateScaler). Python 은 t_low 를 mode 에서 가져오고 t_exhausted 는 기본값을 쓴다.
    double rate_t_low_s = 0.15;
    double rate_ramp_up_s = 0.20;
    double rate_ramp_down_s = 0.10;
    double rate_t_exhausted_s = 0.005;
    bool filter_enabled = true;
    OneEuroParams filter;
    AdmittanceParams admittance;  // enabled 는 capabilities 반영 후의 값
    LimiterParams limiter;        // capabilities 반영 후의 값 (더 보수적인 쪽)
    int hal_fault_after = 3;          // ok=false 가 이만큼 연속되면 FAULT
    double hal_stale_after_ms = 50.0; // 측정 시각이 이 시간 동안 안 바뀌면 FAULT (0 이면 끔)
    // 기동 시 정책 (첫 TrackPlan 이 오기 전까지)
    BlendMode blend_mode = BlendMode::OffsetDecay;
    double blend_tau_s = 0.15;
    double max_corr_speed = 0.25;
    double max_corr_ang_speed = 1.5;
    int safe_eef = 0;
};

// 로봇 사양을 빠른 경로 설정에 반영한다 (control_layer ControlLoop.apply_capabilities 의 빠른 경로 몫).
// 항상 더 보수적인 쪽: 속도·가속도 한계는 min, 힘 추정이 없으면 Admittance 끔.
// 작업공간 교집합과 자세 자유도(회전 성분 걷어내기)는 느린 경로(Python 검증)의 몫이다.
inline void apply_capabilities(FastConfig& cfg, const RobotCapabilities& caps) noexcept
{
    cfg.limiter.v_max = std::min(cfg.limiter.v_max, caps.v_max);
    cfg.limiter.a_max = std::min(cfg.limiter.a_max, caps.a_max);
    cfg.limiter.w_max = std::min(cfg.limiter.w_max, caps.w_max);
    cfg.limiter.alpha_max = std::min(cfg.limiter.alpha_max, caps.alpha_max);
    if (!caps.supports_force) cfg.admittance.enabled = false;
}

// 한 틱의 결과. 골든 비교와 (P2) FastState 발행에 쓴다.
struct TickResult {
    Pose target;          // HAL 로 보낸 pose
    int eef = 0;
    ControlMode mode = ControlMode::Idle;
    std::uint32_t epoch = 0;
    PlayOutput play;
    Pose measured;
    Pose filtered;        // 필터 출력 (Admittance·리미터 전)
    double filt_mm = 0.0;
    double adm_mm = 0.0;
    bool plan_accepted = false;
    bool plan_dropped = false;
};

class FastLoop {
public:
    FastLoop(HalClient& hal, const FastConfig& cfg) noexcept;

    void setup(std::int64_t now_ns) noexcept;

    // plan: 이번 틱에 새로 도착한 궤적 (없으면 nullptr)
    TickResult tick(std::int64_t now_ns, const TrackPlan* plan) noexcept;

    // FAULT 해제 (사람이 확인한 뒤). 현재 측정 pose 에서 다시 시작한다.
    bool resume(std::int64_t now_ns) noexcept;

    // 느린 경로가 추정한 AI 지연 지터 [ms] (필터 cutoff 조정용)
    void set_jitter_ms(double jitter_ms) noexcept { jitter_ms_ = jitter_ms; }

    const ModeMachine& mode() const noexcept { return mode_; }
    const SequencePlayer& player() const noexcept { return player_; }
    const OffsetBlender& blender() const noexcept { return blender_; }
    const RateScaler& rate_scaler() const noexcept { return rate_; }
    const PoseRateLimiter& limiter() const noexcept { return limiter_; }
    const PoseHistory<>& history() const noexcept { return history_; }
    int hal_bad() const noexcept { return hal_bad_; }
    std::uint64_t tick_count() const noexcept { return tick_count_; }
    std::uint64_t plans_accepted() const noexcept { return plans_accepted_; }
    std::uint64_t plans_dropped() const noexcept { return plans_dropped_; }

private:
    void check_hal_health(std::int64_t now_ns, const RobotState& state) noexcept;
    bool accept_plan(const TrackPlan& plan) noexcept;

    HalClient& hal_;
    FastConfig cfg_;
    double dt_s_;

    PoseHistory<> history_;
    ModeMachine mode_;
    OffsetBlender blender_;
    RateScaler rate_;
    SequencePlayer player_;
    PoseOneEuro filter_;
    Admittance admittance_;
    PoseRateLimiter limiter_;

    int safe_eef_;
    double jitter_ms_ = 0.0;
    int hal_bad_ = 0;
    std::int64_t last_meas_t_ns_ = -1;
    int stale_ticks_ = 0;
    // 이 epoch 보다 먼저 만들어진 궤적은 받지 않는다 (FAULT 이전에 만든 궤적이 복귀 후에 도착하는 경우)
    std::uint32_t min_plan_epoch_ = 0;
    bool started_ = false;
    std::uint64_t tick_count_ = 0;
    std::uint64_t plans_accepted_ = 0;
    std::uint64_t plans_dropped_ = 0;
};

}  // namespace ctl
