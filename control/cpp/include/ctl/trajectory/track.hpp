// 절대 목표 궤적 + 시간축 샘플링. control_layer/trajectory/chunk_track.py 의 sample() 부분.
//
// 증분 -> 누적 절대 knot 변환은 느린 경로(Python)가 이미 끝냈다. 여기서는 받은 knot 을
// 1 kHz 로 샘플링만 한다.
//
//   knot k 의 시각 = anchor_time_ns + k * dt_ns   (k = 0..n, knot 0 = anchor)
//   sample(t) 의 t 는 궤적의 로컬 시간(play time). 벽시계가 아니다.
#pragma once

#include "ctl/geometry/se3.hpp"

#include <cstdint>

namespace ctl {

inline constexpr int kMaxSteps = 64;  // protocol/messages.py MAX_STEPS

enum class BlendMode : std::uint8_t { OffsetDecay = 0, Shift = 1, Hard = 2 };

// 느린 경로 -> 빠른 경로로 넘어오는 "재생할 궤적". 고정 크기 POD (공유메모리에 그대로 실린다).
struct TrackPlan {
    std::uint32_t seq_id = 0;
    std::uint32_t snap_id = 0;
    std::uint32_t policy_id = 0;
    std::uint32_t epoch = 0;          // 느린 경로가 이 궤적을 만들 때 본 epoch
    std::int64_t t_obs_ns = 0;        // E2E 지연 측정용
    std::int64_t t_recv_ns = 0;
    std::int64_t anchor_time_ns = 0;
    std::int64_t dt_ns = 0;
    std::int64_t switch_time_ns = 0;  // max(now, anchor_time) — 이 시각에 전환
    std::uint32_t n = 0;              // 스텝 수 (knot 은 n+1 개)

    double pos[kMaxSteps + 1][3]{};
    double quat[kMaxSteps + 1][4]{};
    double ang[kMaxSteps][3]{};       // knot 간 각속도 (piecewise constant)
    std::uint8_t eef[kMaxSteps + 1]{};

    // 이 궤적에 적용할 정책 값
    BlendMode blend_mode = BlendMode::OffsetDecay;
    std::uint8_t safe_eef = 0;
    double tau_s = 0.15;
    double max_corr_speed = 0.25;
    double max_corr_ang_speed = 1.5;
};

struct TrackSample {
    Pose pose;
    Vec3 lin_vel{};  // m/s   (월드)
    Vec3 ang_vel{};  // rad/s (월드)
    int eef = 0;
};

// TrackPlan 을 소유하고 샘플링한다. 할당 없음.
class Track {
public:
    void assign(const TrackPlan& plan) noexcept;

    const TrackPlan& plan() const noexcept { return plan_; }
    std::uint32_t seq_id() const noexcept { return plan_.seq_id; }
    int n() const noexcept { return static_cast<int>(plan_.n); }
    std::int64_t anchor_time_ns() const noexcept { return plan_.anchor_time_ns; }
    std::int64_t dt_ns() const noexcept { return plan_.dt_ns; }

    std::int64_t end_time_ns() const noexcept { return plan_.anchor_time_ns + plan_.n * plan_.dt_ns; }
    double remaining_s(std::int64_t play_t_ns) const noexcept;
    double phase(std::int64_t play_t_ns) const noexcept;

    // 위치: Catmull-Rom (C1), 자세: 인접 knot slerp, EEF: 지금 실행 중인 스텝의 값
    TrackSample sample(std::int64_t play_t_ns) const noexcept;

private:
    Vec3 knot(int i) const noexcept;
    Quat quat(int i) const noexcept;

    TrackPlan plan_{};
    double dt_s_ = 0.0;
};

}  // namespace ctl
